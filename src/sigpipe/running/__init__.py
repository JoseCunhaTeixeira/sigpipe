"""The way to run, on the objects' base alone.

- tasks.py: a stop requested between tasks (Stopped, check), tasks a few at once in threads
  (threaded).
- workers.py: one thread each for a job's worker processes (one_thread_each).
- scheduling.py: work in parts on a pool's workers (Scheduler), a worker's start.
- stopping.py: work stopped on request (finished), a task's outputs staged (staging), then
  committed or undone (commit, undo).
- caching.py: a cache keyed by content and the code's version (Cache, using, code_version,
  file_hash).
- locking.py: a file locked across processes (lock_file, unlock_file).
"""
