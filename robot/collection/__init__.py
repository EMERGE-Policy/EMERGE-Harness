"""Online collection of VLA phase clips for later fine-tuning.

The driver side records executed frames and cuts them into phase clips
(:mod:`robot.collection.segmenter`), which wait in an on-disk review queue
(:mod:`robot.collection.queue`). The agent-side reviewer keeps or discards each
clip and writes kept clips in the training data format
(:mod:`robot.collection.dataset`).
"""
