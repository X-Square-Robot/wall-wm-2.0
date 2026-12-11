"""Spawned scheduler: isolate admission/control Python work from trainer rank 0."""
import logging
import multiprocessing as mp
import os
import traceback


def _serve(conn, spec, cfg, kwargs):
    svc = None
    try:
        from x2robot_dataset_v2.datasets.x2robot_dataset import X2RobotDataset
        from x2robot_dataset_v2.streaming.config import bootstrap_scheduler
        # Same component factory as probe workers; never construct a dataset.
        chain = X2RobotDataset._components_from_cfg(
            cfg)['filter_chain']
        url, svc = bootstrap_scheduler(spec, chain, cfg, **kwargs)
        conn.send(('ready', url))
        # EOF also handles abrupt parent exit without leaving an orphan server.
        try:
            conn.recv()
        except EOFError:
            pass
    except BaseException:
        try:
            conn.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            logging.exception('scheduler subprocess failed')
        raise
    finally:
        if svc is not None:
            svc.stop()
        conn.close()


class SchedulerProcess:
    def __init__(self, process, conn):
        self.process = process
        self.conn = conn
        self.owner_pid = os.getpid()
        self.stopped = False

    def stop(self):
        if self.stopped or os.getpid() != self.owner_pid:
            return
        self.stopped = True
        try:
            if self.process.is_alive():
                self.conn.send('stop')
        except (BrokenPipeError, EOFError, OSError):
            pass
        finally:
            self.conn.close()
        self.process.join(timeout=120)
        if self.process.is_alive():
            logging.error('scheduler shutdown timed out; terminating owned child')
            self.process.terminate()
            self.process.join(timeout=10)


def bootstrap_scheduler_process(spec, cfg, **kwargs):
    ctx = mp.get_context('spawn')  # Never fork a CUDA-initialized trainer.
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_serve, args=(child, spec, cfg, kwargs),
                       name='dataset-scheduler', daemon=False)
    proc.start()
    child.close()
    handle = SchedulerProcess(proc, parent)
    try:
        timeout = float(spec.scheduler.get('startup_timeout_s', 3600))
        if not parent.poll(timeout):
            raise TimeoutError('scheduler subprocess bootstrap timed out')
        status, payload = parent.recv()
        if status != 'ready':
            raise RuntimeError('scheduler subprocess bootstrap failed:\n' + payload)
        return payload, handle
    except BaseException:
        handle.stop()
        raise
