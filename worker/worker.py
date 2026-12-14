import os
import sys

from redis import Redis
from rq import Queue, SpawnWorker, Worker


redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
queue_name = os.getenv("QUEUE_NAME", "sipp_jobs")

connection = Redis.from_url(redis_url)
queue = Queue(queue_name, connection=connection)

# macOS scientific libraries such as PyTorch, OpenCV, Open3D, and Blender
# can crash when RQ creates jobs using os.fork(). SpawnWorker starts a clean
# child process with os.spawn() instead.
if sys.platform == "darwin":
    worker_class = SpawnWorker
    worker_type = "SpawnWorker"
else:
    worker_class = Worker
    worker_type = "Worker"

print(f"Redis: {redis_url}")
print(f"Queue: {queue_name}")
print(f"Worker type: {worker_type}")

worker = worker_class(
    [queue],
    connection=connection,
)

worker.work()