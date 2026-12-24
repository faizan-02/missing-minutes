# The Missing Minutes: report

Table: [results/table.md](results/table.md). Full log: [NOTES.md](NOTES.md).

## Choices

I used Market-1501. It is small enough to test in full on a laptop, and I could check my baseline against published numbers. MSMT17 is closer to this building, with 15 cameras and some indoor scenes, but it is larger and access must be arranged. CUHK03 has fewer test images. The authors of DukeMTMC-reID withdrew it over privacy.

Market-1501 is still a poor copy of this building: filmed outdoors, with only six cameras, some overlapping views and visible faces.

I started from OSNet x1.0, which was designed for this task and is already small. My test gave 94.4 Rank-1, against 94.2 published.

## What I did

I replaced it with a narrower version, OSNet x0.25. On one thread of my laptop, speed went from 39.9 to 240.9 photos per second, including reading and preparing each photo. That is 6.0 times faster. Accuracy (mAP) fell from 83.6 to 77.4. I fixed the rule for picking a model before seeing how accurate the faster ones were.

If the camera computer gains as much as my laptop did, 30 photos per second becomes 181. In a simulated busy ten minutes, at most 15 photos were waiting.

## What didn't work

- 8-bit models (INT8) were slower than the normal versions of both small models. My processor lacks the instructions they rely on.
- Smaller photos (192x96) were quick, but mAP dropped to 66.8.
- OSNet x0.5 was more accurate (81.3 mAP) but only 2.8 times faster.
- With six threads the gain was only 3.4 times. If the camera computer behaves like that, it will fall behind, so it has to be tested there.
- Blurring heads cut the final model's mAP to 69.1. I did not try retraining to win this back.

## Would I trust the walking times?

Yes, for the typical time of many people between two cameras, if the model is trained on this building's cameras. No, for one person's time, the slowest 10%, or a route through all 60 cameras.

I tested with real photos and invented walks, including people who joined partway. With heads blurred, the median was within 10% of the truth in 95% of sessions. Random matching managed 3%, yet its medians still looked believable, so a sensible number proves little. The slowest 10% passed in only 70% of sessions, and 91% of personal times were that close, where I wanted 95%. Even at 95% correct per step, under 5% of people would be followed through all 60 cameras.

Two things worry me. A model trained somewhere else matched only 12% of walkers. And if matching stops after 10 minutes, anyone delayed by 10 minutes disappears, and that is who managers want to find. A 30 minute limit found 80% of them.

Real timed walks in the building could change my answer either way. Each time should be shown with its number of matches and a range, or "not enough data".
