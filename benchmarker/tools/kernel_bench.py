#!/usr/bin/env python3
"""Drive the kernel benchmark firmware from a local web page.

    python tools/kernel_bench.py /dev/ttyUSB0 [--open]     # serve on port 8000, whole LAN
    python tools/kernel_bench.py --load runs/<stamp>.log

Holds the console on UART0 (the USB-to-UART bridge port: the firmware reads
commands only there). The page starts a run with a button, fills in each kernel
as its result arrives over serial, and saves a run on request: <stamp>.log (raw
console), <stamp>.csv and <stamp>.html (a standalone copy of the report) in
benchmarker/runs/. --load turns any saved console log, e.g. one from
`idf.py monitor | tee`, into the same .csv and .html without a board.

Needs pyserial (not for --load).
"""
import argparse, collections, csv, json, math, queue, socket, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / 'runs'
TEMPLATE = Path(__file__).with_name('kernel_bench_report.html')

# Fields after "CSV,group,op,shape" (see bench_report.c); shape may hold commas.
TAIL = ['impl', 'status', 'iters', 'min_us', 'med_us', 'min_cycles', 'stack_b',
        'heap_int_b', 'heap_ext_b', 'held_b', 'io_b', 'max_abs_err', 'rel_err']
RAN = {'ok', 'PASS', 'FAIL'}
CRASH = ('Guru Meditation', 'abort() was called', 'Backtrace:', 'rst:0x')
IDLE_S = 180            # a running board that says nothing for this long is presumed stuck


def num(s):
    """Parse a CSV number; nan/inf become None so the JSON stays valid."""
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


class Run:
    """Parses the benchmark's console protocol, one line at a time."""

    def __init__(self):
        """An empty run: no META seen yet."""
        self.meta, self.cases, self.total = {}, [], 0
        self.done, self.stopped = False, None    # stopped: why a run ended early

    def feed(self, line):
        """Returns the kind of line it was: meta, run, ref, case, done, ready, err, crash, or None."""
        if line.startswith('META '):
            # key=value pairs; filter is last and may contain spaces.
            head, _, filt = line[5:].partition(' filter=')
            self.__init__()                      # a log may hold several runs: keep the last
            self.meta = {k: int(v) for k, v in (kv.split('=') for kv in head.split())}
            self.meta['filter'] = filt
            self.total = self.meta.get('cases', 0)
            return 'meta'
        if line.startswith('RUN '):
            return 'run'
        if line.startswith('CSV,') and not line.startswith('CSV,group,'):
            parts = line.split(',')[1:]
            if len(parts) < 3 + len(TAIL):
                return None                      # torn line
            row = dict(zip(TAIL, parts[-len(TAIL):]))
            impl = row.pop('impl')
            rec = {k: (v if k == 'status' else num(v)) for k, v in row.items()}
            shape = ','.join(parts[2:-len(TAIL)])
            # ref comes first and pie completes the case; newer firmware adds
            # an mlir line after them (older logs have none: mlir stays None).
            if impl == 'ref':
                self.cases.append({'group': parts[0], 'op': parts[1], 'shape': shape,
                                   'ref': rec, 'pie': None, 'mlir': None})
                return 'ref'
            if impl == 'pie' and self.cases and self.cases[-1]['pie'] is None:
                self.cases[-1]['pie'] = rec
                return 'case'
            if impl == 'mlir' and self.cases and self.cases[-1]['pie'] is not None \
                    and self.cases[-1]['mlir'] is None:
                self.cases[-1]['mlir'] = rec
                return 'case'
            return None
        if line.startswith('BENCH DONE'):
            self.done = True
            return 'done'
        if line.startswith('BENCH READY'):
            return 'ready'
        if line.startswith('BENCH ERR'):
            return 'err'
        if any(c in line for c in CRASH):
            return 'crash'
        return None

    def complete_cases(self):
        """Cases with both their ref and pie rows (a case's pie row comes second)."""
        return [c for c in self.cases if c['pie'] is not None]


# ------------------------------------------------------------------- outputs


def report_data(run, source, captured):
    """What the report page renders."""
    return {'meta': run.meta, 'cases': run.complete_cases(), 'done': run.done,
            'stopped': run.stopped, 'total': run.total, 'source': source, 'captured': captured}


def page(data):
    """The report template with data baked in."""
    blob = json.dumps(data).replace('</', '<\\/')   # can't close the <script> early
    return TEMPLATE.read_text().replace('__BENCH_DATA__', blob, 1)


def write_csv(run, path):
    """One row per implementation per case, in the board's CSV columns."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'op', 'shape'] + TAIL)
        for c in run.cases:
            for impl in ('ref', 'pie', 'mlir'):
                if c.get(impl):
                    w.writerow([c['group'], c['op'], c['shape'], impl] +
                               ['' if c[impl][k] is None else c[impl][k] for k in TAIL[1:]])


def save(run, lines, stem, source, captured):
    """Writes <stem>.log, .csv and a standalone .html."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix('.log').write_text('\n'.join(lines) + '\n')
    write_csv(run, stem.with_suffix('.csv'))
    stem.with_suffix('.html').write_text(page(report_data(run, source, captured)))


# -------------------------------------------------------------------- board


class Board:
    """Owns the serial port: reads the console, starts runs, tracks state for the page.

    status: connecting -> waiting (pinging for BENCH READY) -> ready <-> running.
    busy = the board is mid-run but not one we started; offline = the port is gone.
    """

    def __init__(self, port, baud):
        """Start the serial thread; the page reads state through snapshot()."""
        self.port, self.baud = port, baud
        self.lock = threading.Lock()                # guards everything below
        self.ser = None
        self.status, self.detail = 'connecting', ''
        self.run, self.lines = Run(), []            # current or last run, and its console
        self.started, self.saved = None, None       # run start stamp; its saved name
        self.step = {'k': 0, 'op': ''}              # progress inside the run
        self.console = collections.deque(maxlen=400)
        self.subs = []                              # one queue per open page
        self.ping_at = self.last_rx = 0.0
        threading.Thread(target=self._loop, daemon=True).start()

    # --- page side

    def snapshot(self):
        """Everything the page needs, as one JSON-able dict (call with the lock held)."""
        d = report_data(self.run, self.port, self.started_text())
        d.update(live=True, status=self.status, detail=self.detail, step=self.step,
                 saved=self.saved, has_run=self.started is not None,
                 console=list(self.console)[-200:])
        return d

    def started_text(self):
        """When the current run started, for the page header."""
        return time.strftime('%Y-%m-%d %H:%M', time.localtime(self.started)) if self.started else ''

    def subscribe(self):
        """A queue for one open page, primed with the current state."""
        q = queue.Queue()
        with self.lock:
            self.subs.append(q)
            q.put(('state', self.snapshot()))
        return q

    def unsubscribe(self, q):
        """Drop a closed page's queue."""
        with self.lock:
            self.subs.remove(q)

    def _publish(self, event, data=None):
        """Push to every open page (lock held)."""
        msg = (event, self.snapshot() if event == 'state' else data)
        for q in self.subs:
            q.put(msg)

    def _set(self, status, detail=''):
        """Change the board status and tell every page (lock held)."""
        self.status, self.detail = status, detail
        self._publish('state')

    def start(self, filt):
        """Send "start <filt>" and begin a fresh run. Returns an error message, or None."""
        with self.lock:
            if self.status != 'ready':
                return f'the board is not ready ({self.status})'
            self.run, self.lines = Run(), []
            self.started, self.saved, self.step = time.time(), None, {'k': 0, 'op': ''}
            cmd = f'start {filt}'                    # "start " with nothing after = every case
            self.ser.write((cmd + '\n').encode())
            self.lines.append(f'# sent: {cmd}')
            self.last_rx = time.time()
            self._set('running')
        return None

    def save(self):
        """Save the current run under its start time. Returns (name, None) or (None, error)."""
        with self.lock:
            if not self.run.cases:
                return None, 'nothing to save yet'
            if self.status == 'running':
                return None, 'wait for the run to finish'
            stem = RUNS / time.strftime('%Y%m%d-%H%M%S', time.localtime(self.started))
            save(self.run, self.lines, stem, self.port, self.started_text())
            self.saved = stem.name
            self._publish('state')
            return stem.name, None

    def reset(self):
        """Pulse EN through the bridge's RTS line; the board reboots to BENCH READY."""
        with self.lock:
            if not self.ser:
                return 'the port is not open'
            self.ser.rts = True
            time.sleep(0.1)
            self.ser.rts = False
            if self.status == 'running':
                self.run.stopped = 'reset from the page'
            self.ping_at = time.time() + 2.0         # let it boot before pinging
            self._set('waiting', 'resetting')
        return None

    # --- serial side

    def _loop(self):
        """Serial thread: open the port, read until it fails, retry every 2 s."""
        import serial                                # only needed for a live board
        while True:
            try:
                s = serial.Serial()
                # Both lines low: on the bridge's auto-reset circuit that means "run".
                s.port, s.baudrate, s.timeout, s.dtr, s.rts = self.port, self.baud, 0.2, False, False
                s.open()
                with self.lock:
                    self.ser, self.ping_at = s, 0.0
                    self._set('waiting')
                self._read(s)
            except (serial.SerialException, OSError) as e:
                with self.lock:
                    self.ser = None
                    if self.status == 'running':
                        self.run.stopped = 'the serial port went away'
                    self._set('offline', str(e))
                time.sleep(2.0)                      # then try to reopen

    def _read(self, s):
        """Read console lines until the port fails. While idle, ping a board that
        has not said BENCH READY, and give up on a run that has gone quiet."""
        buf = b''
        while True:
            chunk = s.read(s.in_waiting or 1)        # b'' after the 0.2 s port timeout
            now = time.time()
            with self.lock:
                if not chunk:
                    if self.status in ('waiting', 'busy') and now >= self.ping_at:
                        s.write(b'ping\n')          # ask until it answers BENCH READY
                        self.ping_at = now + 1.0
                    if self.status == 'running' and now - self.last_rx > IDLE_S:
                        self.run.stopped = f'no output for {IDLE_S} s'
                        self._set('waiting')
                    continue
                buf += chunk
                while b'\n' in buf:
                    raw, buf = buf.split(b'\n', 1)
                    self._line(raw.decode('utf-8', 'replace').rstrip('\r'), now)

    def _line(self, line, now):
        """One console line (lock held)."""
        self.console.append(line)
        self._publish('line', line)
        if self.status != 'running':
            if line.startswith('BENCH READY'):
                if self.status != 'ready':
                    self._set('ready')
            elif line.startswith('RUN ') and self.status != 'busy':
                self._set('busy')                    # someone else's run, e.g. typed in a monitor
            elif any(c in line for c in CRASH):
                self._set('waiting', 'the board restarted')
            return
        self.lines.append(line)
        self.last_rx = now
        kind = self.run.feed(line)
        if kind == 'run':                            # "RUN k/n group/op"
            k, op = line[4:].split(' ', 1)
            self.step = {'k': int(k.split('/')[0]), 'op': op}
            self._publish('state')
        elif kind in ('meta', 'case'):
            self._publish('state')
        elif kind == 'done':
            self._set('ready')                       # firmware prints READY right after
        elif kind == 'err':                          # the command arrived garbled: say so now
            self.run.stopped = f'the board refused the command ({line[len("BENCH ERR "):]})'
            self._set('ready')                       # rather than "running" until IDLE_S
        elif kind == 'crash':
            self.run.stopped = 'the board crashed (see the console)'
            self._set('waiting', 'the board crashed')
        elif kind == 'ready':                        # READY without DONE: it rebooted mid-run
            self.run.stopped = 'the board restarted mid-run'
            self._set('ready')


# --------------------------------------------------------------------- http


def handler(board):
    """The HTTP request handler class, bound to one Board."""
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):                   # keep the terminal quiet
            pass

        def _send(self, code, body, ctype='application/json'):
            """Send a complete response."""
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            """Send obj as JSON."""
            self._send(code, json.dumps(obj))

        def do_GET(self):
            """The live page, the event stream, the saved-run list and saved files."""
            if self.path == '/':
                self._send(200, page({'live': True}), 'text/html; charset=utf-8')
            elif self.path == '/api/events':
                self._events()
            elif self.path == '/api/runs':
                runs = sorted((p.name for p in RUNS.glob('*.html')), reverse=True) if RUNS.exists() else []
                self._json(200, runs)
            elif self.path.startswith('/runs/'):
                p = RUNS / Path(self.path[6:]).name  # basename only: no walking out of runs/
                types = {'.html': 'text/html; charset=utf-8', '.csv': 'text/csv', '.log': 'text/plain'}
                if p.suffix in types and p.is_file():
                    self._send(200, p.read_bytes(), types[p.suffix])
                else:
                    self._json(404, {'error': 'no such run'})
            else:
                self._json(404, {'error': 'not found'})

        def do_POST(self):
            """Run, save and reset, each answering {"error": ...}; 409 when refused."""
            n = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(n) or b'{}')
            if self.path == '/api/start':
                err = board.start(str(body.get('filter', '')).strip()[:90])
                self._json(409 if err else 200, {'error': err})
            elif self.path == '/api/save':
                name, err = board.save()
                self._json(409 if err else 200, {'error': err, 'name': name})
            elif self.path == '/api/reset':
                err = board.reset()
                self._json(409 if err else 200, {'error': err})
            else:
                self._json(404, {'error': 'not found'})

        def _events(self):
            """Server-sent events: the full state on each change, plus raw console lines."""
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            q = board.subscribe()
            try:
                while True:
                    try:
                        event, data = q.get(timeout=15)
                        msg = f'event: {event}\ndata: {json.dumps(data)}\n\n'
                    except queue.Empty:
                        msg = ': keepalive\n\n'      # notices a closed tab
                    self.wfile.write(msg.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                board.unsubscribe(q)
    return H


def lan_ip():
    """This machine's address on the LAN (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))
            return s.getsockname()[0]
    except OSError:
        return '127.0.0.1'


def serve(a):
    """Run the web server for a board on a.port until ctrl+c."""
    try:
        import serial                                # noqa: F401 - checked here, used by Board
    except ImportError:
        sys.exit(f'pyserial is not installed for {sys.executable}.\n'
                 f'Run `pip install pyserial`.')
    board = Board(a.port, a.baud)
    srv = ThreadingHTTPServer((a.host, a.http), handler(board))
    srv.daemon_threads = True
    host = lan_ip() if a.host == '0.0.0.0' else a.host
    url = f'http://{host}:{a.http}/'
    print(f'kernel bench on {a.port}: {url}  (ctrl+c to quit)')
    if a.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def load(a):
    """Render a saved console log to .csv and .html, without a board."""
    src = Path(a.load)
    run, lines = Run(), src.read_text(errors='replace').splitlines()
    for line in lines:
        run.feed(line.rstrip('\r'))
    if not run.done:
        run.stopped = 'the log ends before BENCH DONE'
    stem = Path(a.out) if a.out else src.with_suffix('')
    write_csv(run, stem.with_suffix('.csv'))
    stem.with_suffix('.html').write_text(page(report_data(run, src.name, time.strftime('%Y-%m-%d %H:%M'))))
    print(f'{len(run.complete_cases())} kernels\nreport {stem.with_suffix(".html")}\ncsv    {stem.with_suffix(".csv")}')
    if a.open:
        webbrowser.open(stem.with_suffix('.html').resolve().as_uri())


def main():
    """Parse the command line and serve, or --load."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('port', nargs='?', help='serial port of UART0, e.g. /dev/ttyUSB0')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--host', default='0.0.0.0',
                    help='address to serve on (default: every interface; 127.0.0.1 = this machine only)')
    ap.add_argument('--http', type=int, default=8000, help='port to serve on')
    ap.add_argument('--open', action='store_true', help='open the page in a browser')
    ap.add_argument('--load', help='render a saved console log to .csv and .html instead')
    ap.add_argument('--out', help='with --load: output path without extension')
    a = ap.parse_args()
    if a.load:
        load(a)
    elif a.port:
        serve(a)
    else:
        ap.error('give a serial port, or --load a log')


if __name__ == '__main__':
    main()
