# Video-only court + bounce MVP

This is a separate, offline workflow. It does not use camera configuration,
saved calibration, player/paddle inference, multi-view fusion, or IN/OUT rules.
The legacy web interface and training assets remain unchanged.

From the repository root in the existing Python environment:

    python -m pickvar.video_bounce --video /path/to/input.mp4 --model models/ball_best.pt --output outputs/bounce_demo

To test court recognition without any model weights:

    python -m pickvar.video_bounce --video /path/to/input.mp4 --court-only --output outputs/court_demo

If you have a specialized side ball model, pass its path instead. The
repository does not distribute model weights. To smoke-test using the generic
COCO sports-ball detector (may download weights and frequently miss pickleballs):

    python -m pickvar.video_bounce --video /path/to/input.mp4 --allow-generic --max-frames 300

Outputs:
* annotated.mp4: yellow estimated court lines, green observed ball, red candidate
  impact marker; silent constant-FPS review video.
* result.json: source timestamps, observed ball centers, per-video court
  projections (null when unavailable), fractional-frame candidate impacts,
  visual evidence, approximate contact pixels and optional metric court points.

The detector tries both existing court geometries, including rotated images.
A rectangle alone is insufficient: interior painted lines must be supported.
Partial side-on court detections are explicitly flagged. Geometry is refreshed
every half second. Small corner jitter is smoothed with EMA (alpha .2). A failed
refresh holds the last court for at most `analyze.video_bounce.court_hold_s`
(default 2 seconds), explicitly marked `held`; these projections require review.
Two consistent refreshes are needed to accept a large corner displacement.
Geometry epochs prevent interpolation and bounce fitting across that change.
Court refreshes never reset the ball tracker. Cuts and resumed frozen video
still split tracks. The existing frame-difference cut detector remains heuristic.
No saved homography is reused. The A/B court orientation is arbitrary.

The bounce fit needs at least three real detections on either side of the
estimated impact. The CLI uses up to four per leg (`leg_points`) and a small
consensus line fit; one outlier can be excluded when three observations agree.
It permits up to four missing frames between measured observations
(`max_missing_frames`), with a bounded total time span. Predicted and interpolated
points are never supporting evidence. Thresholds use image width relative to
1280 and presentation-time velocities relative to 60 FPS. Output coordinates,
radii and fit residuals remain in original-image pixels. This does not yet
compensate for perspective or local ball size, and the horizontal-impulse gate
remains conservative until labeled evaluation justifies changing it.
`evidence_frames`, `rejected_frames` and `missing_frames` expose fit support.
`bounce_diagnostics` counts each rejection gate, raw accepted windows and final
selected contacts. Counts combine both trajectory hypotheses, before geometry
filtering and event deduplication; they are diagnostic counts, not accuracy.
Tile search now honors the shared ball-search config and preserves ball-box radii
in original-image coordinates across full-frame and crop passes.

 Smooth arcs, long gaps, and cross-scene fits are rejected. A distinct
shadow convergence may independently support a candidate. Neither signal is
proof of floor contact; volleys, net touches, reflections and occlusion can
still produce false positives or missed events. Image-box bottom or overhead
center are approximate contact proxies, not a 3D reconstruction. The result
does not provide a certified uncertainty or line verdict. All candidates need review.

Tests (synthetic, not physical accuracy):

    python -m pytest -q tests/test_video_bounce.py

Real validation: use multiple unrelated clips with visible court paint and
manually mark actual court corners, ball bounces, and non-bounce turns. Compare
court overlay, bounce recall/precision and pixel contact error. A cropped,
obstructed or unsuitable video may return no court or no candidate. Missing
results are preferable to inventing geometry or an impact.

## Manual labels and bounce evaluation

Start with about 300 bounces from 20–30 fully reviewed clips spanning venues,
lighting, camera distances, FPS and resolutions. Include reviewed clips with no
bounce and annotate confusing racket/net turns as `hit`. Keep clips from the
same match in one split; freeze a held-out test set before tuning gates.

```bash
python -m pickvar.bounce_evaluation label --video data/videos/clip.mp4 --labels data/bounce_labels.csv
python -m pickvar.video_bounce --video data/videos/clip.mp4 --output outputs/clip
python -m pickvar.bounce_evaluation evaluate --labels data/bounce_labels.csv --results outputs/clip/result.json --tolerance 2 --output outputs/bounce_metrics.json
```

The annotation tool needs a desktop OpenCV window. `a/d` moves one frame,
`j/l` ten frames; click the ball then `b` marks a bounce or `h` a non-bounce turn.
`x` deletes the current frame's label; `q` saves. Reopening preserves labels.
CSV columns are `video,frame,type,x,y`; frames are zero-based original video
indices and x/y are optional original-image ball-center coordinates. A `none`
row records a reviewed negative clip. Saving records work, but evaluation must
only use clips whose **entire duration has been reviewed**; partially labeled
clips distort precision. Use exactly the same video path for labeling and
analysis. No automatic detection is turned into ground truth.

Supply one result JSON for every labeled clip, even if it contains no contacts.
Multiple result files follow `--results`. The evaluator maximizes one-to-one
matches within ±2 frames, then minimizes timing error. Duplicate detections count
as false positives. It exports aggregate precision/recall/F1, timing error,
per-video counts, missed frames and false-positive frames. Coordinates are
retained for later contact-location evaluation; this scorer measures timing only.
All CLI contact candidates, including shadow-supported ones, enter the score.
No accuracy claim is made without real manual labels.

Run the regression tests without extra test dependencies:

```bash
python -m unittest discover -s tests -p test_bounce_improvements.py -v
```

## Next data/model work

Sample every frame near manually labeled impacts, and add negative frames from
new videos. Extend detector data by 10–20 independent videos (300–500 reviewed
images each), then compare each candidate model against the frozen labels.
A temporal detector (TrackNet/WASB style), a trajectory classifier and a court
landmark model remain separate training work; this change does not train or
substitute such models. For court keypoints, use `06_calibrate_court.py` and the
existing landmarks as a starting annotation convention, then fit homographies
with RANSAC on visible, non-collinear landmarks and verify against painted lines.
The current paint detector still supplies court observations.
