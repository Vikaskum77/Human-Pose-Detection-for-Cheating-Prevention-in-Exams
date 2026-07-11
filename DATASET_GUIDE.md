# Dataset Recording Guide

Use this guide while recording videos with your friends.

## Minimum Demo Dataset

For a small college demo:

```text
20 normal videos
20 suspicious videos
10-30 seconds each
same camera position as exam setup
```

More data gives better results. Try to record different people, lighting, clothes, and seating positions.

## Folder Placement

Put videos here:

```text
dataset/
  normal/
    normal_01.mp4
    normal_02.mp4

  suspicious/
    suspicious_01.mp4
    suspicious_02.mp4
```

## Normal Video Actions

Record examples like:

- Writing normally
- Looking at the answer sheet or screen
- Small natural head movement
- Normal hand movement
- Face visible most of the time
- No phone, book, or extra person

## Suspicious Video Actions

Record examples like:

- Repeated left/right head movement
- Continuous looking down away from answer sheet/screen
- Face not visible for a long time
- Phone visible
- Book visible in a closed-book exam
- Extra person appearing
- Repeated hand near face or mouth
- Body leaning left/right repeatedly

## Recording Rules

- Keep the camera angle similar across videos.
- Do not mix multiple behaviors too heavily in one suspicious video at the beginning.
- Record each suspicious type separately first, then record mixed examples later.
- Keep video filenames simple: `normal_01.mp4`, `suspicious_phone_01.mp4`, `suspicious_head_01.mp4`.
- Get permission from everyone being recorded.

## Important Testing Rule

Split by video, not by frame.

Correct:

```text
Training: normal_01.mp4, suspicious_01.mp4
Testing:  normal_10.mp4, suspicious_10.mp4
```

Wrong:

```text
Frames from normal_01.mp4 in training and testing
```

The training script already uses video-level splitting.
