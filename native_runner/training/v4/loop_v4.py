"""daybreak loop.py 等价物：围绕 PPO run 的提升环路（本地进程版）。

    python -m native_runner.training.v4.loop_v4 RUN

RUN/loop.json 配置（见 LOOP_DEFAULTS；"jobs" 映射名字到 {cmd, cwd?}——本机
直接 spawn 子进程并用 pid 监督，替代 daybreak 的 sbatch/squeue）。每分钟：
- Jobs：没在跑的 job 重启（learner 从 RUN/latest.pt 恢复）。metrics.jsonl
  静默超过 hang_min 的 learner 被杀掉重启。
- Gates：league-checkpoints/ 下每个新快照（取最新者）跑评估赛
  （RUN/eval.json 由本控制器写出，trainer 的 --eval-frac 收集槽消费并回写
  evals.jsonl）：对 champion champion_games 局 + 每个 benchmark
  bench_games 局。局数够后：对 champion >= promote 且 benchmark 均值不低于
  champion 的 bench_drop 内 → 晋升 league/ + champion.json（learner 的 KL
  参照随之切换）。
- Rollback：连续 rollback_after 个 gate 对 champion 低于 worse，或熵崩塌
  （连续 3 个非 value_only update entropy < min_entropy）→ learner 回滚到
  champion 的全量 checkpoint（rollback.json）。初始 champion 无 ckpt 可回
  时环路停止（设置本身有问题而非运气）。
- Stop：连续 stall_after 个 gate 无晋升，或超过 max_hours：全部 job 停掉。
- Report：RUN/report.md（每分钟重写）+ RUN/loop-events.log。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LOOP_DEFAULTS = dict(promote=0.55, worse=0.45, bench_drop=0.03, champion_games=400, bench_games=200,
                     eval_timeout_min=90, rollback_after=2, stall_after=10, hang_min=30, min_entropy=0.05,
                     max_hours=72.0, keep_ckpts=3)


def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M')


def fmt(x):
    return '-' if x is None else f'{x:.1%}'


class LoopV4:
    def __init__(self, run):
        self.run = run
        self.cfg = {**LOOP_DEFAULTS, **json.loads((run / 'loop.json').read_text())}
        for name, path in [*self.cfg['benchmark'].items(), (self.cfg['champion']['name'], self.cfg['champion']['path'])]:
            if re.fullmatch(r'update-\d{8}', name) and Path(path).resolve().parent.parent != run.resolve():
                raise SystemExit(f'{name} ({path}): update-* 名字是本 run 的快照；换个名字')
        path = run / 'loop-state.json'
        self.state = json.loads(path.read_text()) if path.exists() else dict(
            started=time.time(), champion=self.cfg['champion'], champion_ckpt=None, jobs={}, restarts={},
            gates=[], pending=None, bench={}, fails=0, worse=0, rollbacks=0, stopped=None)
        self.write_champion()

    # ---- small files ----
    def save(self):
        tmp = self.run / 'loop-state.tmp'
        tmp.write_text(json.dumps(self.state, indent=1))
        tmp.replace(self.run / 'loop-state.json')

    def put(self, name, data):
        tmp = self.run / f'{name}.tmp'
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.run / f'{name}.json')

    def event(self, text):
        with (self.run / 'loop-events.log').open('a') as f:
            f.write(f'{now()} {text}\n')

    def write_champion(self):
        self.put('champion', self.state['champion'])

    def metrics(self, n=5):
        path = self.run / 'metrics.jsonl'
        if not path.exists():
            return []
        with path.open('rb') as f:
            f.seek(0, 2)
            start = max(0, f.tell() - 40000 * n)
            f.seek(start)
            lines = f.read().decode(errors='replace').splitlines()[1 if start else 0:]
        rows = []
        for line in lines[-n:]:
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows

    def scores(self):
        out = {}
        path = self.run / 'evals.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                out.setdefault(row['eval'], []).append(row['score'])
        return out

    # ---- jobs（本地进程监督；daybreak 用 squeue/sbatch/scancel）----
    @staticmethod
    def _alive(pid):
        if not pid:
            return False
        try:
            with open(f'/proc/{int(pid)}/stat', 'rb') as f:
                return f.read().split(b') ')[1].split(b' ')[0] != b'Z'
        except (OSError, IndexError):
            return False

    def jobs(self):
        alive = {}
        for name, spec in self.cfg['jobs'].items():
            command = spec['cmd'] if isinstance(spec, dict) else spec
            pidfile = self.run / f'.job-{name}.pid'
            job = self.state['jobs'].get(name)
            running = job and self._alive(job)
            if running:
                alive[name] = ['RUNNING']
                continue
            if job:
                self.state['restarts'][name] = self.state['restarts'].get(name, 0) + 1
                self.event(f'job {name}: pid {job} gone; restarting')
            proc = subprocess.Popen(command, shell=True,
                                    cwd=spec.get('cwd') if isinstance(spec, dict) else None,
                                    stdout=(self.run / f'.job-{name}.log').open('ab'),
                                    stderr=subprocess.STDOUT, start_new_session=True)
            pidfile.write_text(str(proc.pid))
            self.state['jobs'][name] = proc.pid
            self.event(f'job {name}: started pid {proc.pid}')
            alive[name] = ['PENDING']
        learner = self.state['jobs'].get('learner')
        metrics = self.run / 'metrics.jsonl'
        if learner and alive.get('learner') == ['RUNNING'] and \
                (not metrics.exists() or time.time() - metrics.stat().st_mtime > 60 * self.cfg['hang_min']):
            try:
                import os, signal
                os.killpg(learner, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            self.event(f"learner pid {learner} silent for {self.cfg['hang_min']} min: killed")
        return alive

    def stop(self, reason):
        import os, signal
        for job in self.state['jobs'].values():
            try:
                os.killpg(int(job), signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        self.put('eval', {'matches': []})
        self.state['stopped'] = f'{now()}: {reason}'
        self.event(f'STOPPED: {reason}')

    # ---- gates ----
    def matches(self, name, path):
        c, cfg = self.state['champion'], self.cfg
        out = [dict(id=f'{name}:{c["name"]}', a=[name, path], b=[c['name'], c['path']], games=cfg['champion_games'])]
        if cfg.get('champion_mirror'):
            out[0]['mirror_deck'] = True
        for b, bpath in cfg['benchmark'].items():
            out.append(dict(id=f'{name}:{b}', a=[name, path], b=[b, bpath], games=cfg['bench_games']))
            if c['name'] not in self.state['bench']:
                out.append(dict(id=f'{c["name"]}:{b}', a=[c['name'], c['path']], b=[b, bpath], games=cfg['bench_games']))
        return out

    def gates(self, scores):
        pending, cfg = self.state['pending'], self.cfg
        if pending is None:
            done = max((g['name'] for g in self.state['gates']), default='')
            snaps = sorted(p for p in (self.run / 'league-checkpoints').glob('update-*.pt') if p.stem > done)
            if not snaps:
                return
            newest = snaps[-1]
            pending = self.state['pending'] = dict(name=newest.stem, path=str(newest), started=time.time(),
                                                   matches=self.matches(newest.stem, str(newest)))
            self.event(f"gate {newest.stem}: evaluation started ({sum(m['games'] for m in pending['matches'])} games)")
        left = [m for m in pending['matches'] if len(scores.get(m['id'], [])) < m['games']]
        late = time.time() - pending['started'] > 60 * cfg['eval_timeout_min']
        if left and not late:
            self.put('eval', {'gate': pending['name'], 'matches': [
                dict(m, games=m['games'] - len(scores.get(m['id'], []))) for m in left]})
            return
        self.put('eval', {'matches': []})
        self.decide(pending, scores, late and bool(left))
        self.state['pending'] = None

    def decide(self, gate, scores, late):
        cfg, c = self.cfg, self.state['champion']
        mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731
        full = lambda name: all(len(scores.get(f'{name}:{b}', [])) >= cfg['bench_games'] for b in cfg['benchmark'])  # noqa: E731
        bench = {b: mean(scores.get(f"{gate['name']}:{b}", [])) for b in cfg['benchmark']}
        if c['name'] not in self.state['bench'] and full(c['name']):
            self.state['bench'][c['name']] = {b: mean(scores[f"{c['name']}:{b}"]) for b in cfg['benchmark']}
        vs = scores.get(f"{gate['name']}:{c['name']}", [])
        h2h = mean(vs)
        mine = mean([v for v in bench.values() if v is not None])
        theirs = mean([v for v in self.state['bench'].get(c['name'], {}).values() if v is not None])
        complete = full(gate['name']) and (theirs is not None or not cfg['benchmark'])
        row = dict(name=gate['name'], champion=c['name'], h2h=h2h, games=len(vs), bench=bench, bench_mean=mine,
                   champion_bench_mean=theirs, at=now(), minutes=round((time.time() - gate['started']) / 60))
        if h2h is None or len(vs) < cfg['champion_games'] // 2 or (h2h >= cfg['promote'] and not complete):
            row['result'] = 'inconclusive'
        elif h2h >= cfg['promote'] and (not cfg['benchmark'] or mine >= theirs - cfg['bench_drop']):
            row['result'] = 'promoted'
        else:
            row['result'] = 'kept champion'
        self.state['gates'].append(row)
        self.event(f"gate {gate['name']}: {row['result']} (vs {c['name']} {fmt(h2h)} over {len(vs)}, benchmark "
                   f"{fmt(mine)} vs champion's {fmt(theirs)}{', timed out' if late else ''})")
        if row['result'] == 'promoted':
            league = self.run / 'league' / f"{gate['name']}.pt"
            league.parent.mkdir(exist_ok=True)
            shutil.copyfile(gate['path'], league)
            self.state['champion'] = dict(name=gate['name'], path=str(league))
            ckpt = self.run / 'checkpoints' / f"{gate['name']}.pt"
            self.state['champion_ckpt'] = f"checkpoints/{gate['name']}.pt" if ckpt.exists() else None
            self.state['bench'][gate['name']] = bench
            self.state['fails'] = self.state['worse'] = 0
            self.write_champion()
            self.prune()
            return
        if row['result'] == 'inconclusive':
            return
        self.state['fails'] += 1
        self.state['worse'] = self.state['worse'] + 1 if h2h < cfg['worse'] else 0
        if self.state['worse'] >= cfg['rollback_after']:
            self.rollback(f"{self.state['worse']} straight gates below {cfg['worse']:.0%} against the champion")
        if self.state['fails'] >= cfg['stall_after'] and not self.state['stopped']:
            self.stop(f"{self.state['fails']} straight gates without a promotion")

    def rollback(self, why):
        self.state['worse'] = 0
        if not self.state['champion_ckpt']:
            self.stop(f'{why}, and the champion ({self.state["champion"]["name"]}) has no checkpoint to return to')
            return
        self.state['rollbacks'] += 1
        self.put('rollback', dict(id=f"r{self.state['rollbacks']}", path=str(self.run / self.state['champion_ckpt'])))
        self.event(f"rollback {self.state['rollbacks']} to {self.state['champion_ckpt']}: {why}")

    def prune(self):
        keep = {Path(self.state['champion_ckpt'] or '').name}
        ckpts = sorted((self.run / 'checkpoints').glob('update-*.pt'))
        for p in ckpts[:-self.cfg['keep_ckpts']]:
            if p.name not in keep:
                p.unlink()

    def health(self, rows):
        policy_rows = [r for r in rows if not r.get('value_only')][-3:]
        if len(policy_rows) == 3 and all(r.get('entropy', 1.0) < self.cfg['min_entropy'] for r in policy_rows):
            if self.state.get('collapse_seen') != policy_rows[-1].get('version'):
                self.state['collapse_seen'] = policy_rows[-1].get('version')
                self.rollback(f"policy entropy below {self.cfg['min_entropy']} for 3 updates")

    # ---- report ----
    def report(self, alive, rows):
        st, cfg = self.state, self.cfg
        last = rows[-1] if rows else {}
        recent = [r for r in rows if not r.get('value_only')] or rows
        avg = lambda k: sum(r.get(k, 0) for r in recent) / len(recent) if recent else 0  # noqa: E731
        lines = [f"# {self.run.name}: loop report ({now()})", '',
                 f"**Status:** {('STOPPED ' + st['stopped']) if st['stopped'] else 'running'}; "
                 f"{(time.time() - st['started']) / 3600:.1f} h since the loop started",
                 f"**Champion:** {st['champion']['name']} (the KL reference); rollbacks {st['rollbacks']}; "
                 f"gates without promotion {st['fails']} (stop at {cfg['stall_after']})", '']
        if last:
            lines += [f"**Learner:** version {last.get('version')}, update {last.get('update_s')} s",
                      f"**Health:** entropy {avg('entropy'):.3f}, approx_kl {avg('approx_kl'):.4f}, kl_ref "
                      f"{avg('kl_ref'):.4f}", '']
        lines += ['**Jobs:** ' + ', '.join(f"{n} pid {st['jobs'].get(n)} {' '.join(a)} (restarts "
                                          f"{st['restarts'].get(n, 0)})" for n, a in alive.items()), '']
        if st['pending']:
            sc = self.scores()
            lines.append(f"**Gate in progress:** {st['pending']['name']}: " + ', '.join(
                f"{m['id']} {len(sc.get(m['id'], []))}/{m['games']}" for m in st['pending']['matches']))
            lines.append('')
        if st['gates']:
            names = list(cfg['benchmark'])
            lines += ['| Gate | vs champion | Games | Benchmark mean (champion\'s) | ' + ' | '.join(names) +
                      ' | Result | At |', '|' + '---|' * (6 + len(names))]
            for g in st['gates'][-15:]:
                lines.append(f"| {g['name']} | {fmt(g['h2h'])} vs {g['champion']} | {g['games']} | "
                             f"{fmt(g['bench_mean'])} ({fmt(g['champion_bench_mean'])}) | " +
                             ' | '.join(fmt(g['bench'].get(n)) for n in names) + f" | {g['result']} | {g['at']} |")
        events = self.run / 'loop-events.log'
        if events.exists():
            lines += ['', '**Recent events:**', '```', *events.read_text().splitlines()[-12:], '```']
        (self.run / 'report.md').write_text('\n'.join(lines) + '\n')

    def step(self):
        if self.state['stopped']:
            return False
        alive = self.jobs()
        rows = self.metrics()
        self.health(rows)
        self.gates(self.scores())
        if (time.time() - self.state['started']) / 3600 > self.cfg['max_hours'] and not self.state['stopped']:
            self.stop(f"the compute limit of {self.cfg['max_hours']} h")
        self.report(alive, rows)
        self.save()
        return not self.state['stopped']


def main():
    run = Path(sys.argv[1]).expanduser().resolve()
    loop = LoopV4(run)
    loop.event('loop started')
    while loop.step():
        time.sleep(60)
    loop.report({}, loop.metrics())


if __name__ == '__main__':
    main()
