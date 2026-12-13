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
With `adaptive_windows: true`, a failed large window can retry with one shorter
leg. This fallback repairs segment/gap/time/support/intersection failures only;
it cannot bypass low speed, impulse-shape, residual or smooth-flight rejection.
An additional adaptive candidate needs at least seven measured inliers with the
default four-point maximum. Both legs still require three measured inliers and
one common tracking segment, scene and geometry epoch. Existing accepted full
windows are retained. `window_policy`, `leg_sizes` and `parent_rejection` explain
which window produced each trajectory candidate. Set `adaptive_windows: false`
to reproduce the earlier window policy.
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

## Exact frame numbering and legacy label recovery

The annotator now reads decoded frames sequentially and keeps a bounded
128 MiB cache for nearby navigation. Going backward beyond the cache decodes
from the start again. This is slower than random seeking but keeps displayed
frame indices consistent with the analysis engine, including variable-rate
videos. It never uses `CAP_PROP_POS_FRAMES` to select an annotation frame.

Labels made with the earlier random-seek annotator can have incorrect frame
numbers even when the clicked ball position is right. Recover those labels
before evaluating them:

```bash
python -m pickvar.bounce_evaluation recover-seek-labels --labels data/bounce_labels.csv --output data/bounce_labels_recovered.csv --report outputs/hard_train/label_recovery.json
python -m pickvar.bounce_evaluation evaluate --labels data/bounce_labels_recovered.csv --results outputs/hard_train/result.json --output outputs/hard_train/metrics_recovered.json
```

Recovery reproduces the old seeks and matches SHA-256 hashes of the full decoded
images against sequential frames. It creates a separate CSV only if every label
has exactly one matching source frame and no label collisions. Ambiguous or
missing images are reported for review; no approximate matches are accepted.
It never overwrites the input CSV or existing output/report files. Apply it only
once, to labels from the old tool and the original unchanged video, using the
same decoder environment. Do not run it on recovered or newly created labels.
Use the recovered CSV for further annotation and scoring. Recovery corrects
indexing, not whether a manually labeled event is a physical floor contact.

## Audit missed bounces and replay fitting from cached detections

```bash
python -m pickvar.bounce_audit --result outputs/hard_train/result.json --labels data/bounce_labels_recovered.csv --output outputs/hard_train_fit_audit --render
```

This command reuses the exact measured ball points, timestamps and court
snapshots. It decodes the source sequentially to recompute shadow evidence,
then compares the cached window policy with adaptive windows. It does not load
YOLO or use manual labels inside the fitting algorithm. Keep the source video
unchanged. Audit expects labels for exactly one cached video.

Outputs include `index.html`, `audit.json`, before/after result and metric JSON,
per-window traces, and (with `--render`) one frame/trajectory plot per originally
missed bounce. Results remain separate from the original analysis. A baseline
replay check verifies that the cached contacts reproduce before reporting a
comparison; a mismatch fails with an explanation. Replaying a result that already
uses adaptive windows simply compares that policy with itself.

Per-label reasons are derived from full-track attempts whose central brackets
lie within two frames of the label. The report selects the furthest gate reached
and includes all nearby attempts; it does not fit a cropped labeled trajectory,
which would change the edge windows and could invent an apparent recovery.
A lack of three measurements on each side is reported separately. Nearby point
counts do not imply that points share a segment or meet all gap constraints.

On the development clip `hard_train.mp4`, the current replay reproduces the
9 TP / 1 FP / 19 FN baseline and yields 11 TP / 1 FP / 17 FN with adaptive windows.
Precision changes from 90% to 91.67%, recall from 32.14% to 39.29%, F1 from 47.37%
to 55%. Frames 2212 and 3380 are recovered without losing existing matches.
This is a development result on the clip used for diagnosis, not independent
validation. Baseline audit classifies 11 of the 19 misses as lacking enough
nearby points on one side; the remaining gates need targeted review. Do not
relax them solely to improve this one clip. Keep a second fully labeled video
separate for validation.

## Offline quality mode

`analyze.video_bounce.quality_mode: true` is now the CLI default. Existing
`python -m pickvar.video_bounce` commands automatically add this quality pass
before writing the result and annotated video. Set it to false to retain the
previous model-only/adaptive linear workflow. This setting applies to the
separate offline CLI; it does not switch the web/live pipeline.

The pass preserves every original neural observation and adds bounded image
measurements near those tracks. A grayscale background model identifies compact
moving components without ball-hue thresholds. A short consistent continuation
must contain at least two new observations; ambiguous proposals, scene/geometry
boundaries and long gaps stop extension. No missing position is synthesized.
Foreground/background recovery is most suited to a stable camera; it is not a
new trained temporal detector or a guarantee for moving cameras.

These observations use `state: image_det`, `measurement_source: motion_component`,
`model_conf: null` and `motion_contrast`. Their `conf` is an association score,
not a neural probability. The renderer draws them orange; original neural
measurements remain green. Predicted/interpolated points never support fitting.
Image support is explicitly enabled only in quality mode, each fitted leg still
needs three measured points, and any window using image support needs at least
two original/model-confirmed observations. Components never become YOLO labels.

The quality fit also tests a continuous pair of trajectories with shared image
curvature and a velocity discontinuity. It uses real presentation times,
requires measured support and a substantial improvement over a single smooth
arc, and constrains residuals and impulse shape. Linear fitting now uses measured
neural box size to bound center uncertainty in addition to width/FPS scaling.
These are image-space candidates, not reconstruction of physical acceleration
or proof of ground contact.

A local pose model checks all candidate frames. Only overlap with confident
torso/upper-arm landmarks is used; loose person boxes and feet alone do not
exclude floor bounces. This context filter can still err under occlusion or
perspective. Missing local pose weights are recorded as
`quality_pass.context_available: false`; no weights are downloaded implicitly.

To enhance an existing result without repeating ball YOLO inference:

```bash
python -m pickvar.enhance_bounces --result outputs/hard_train_fit_audit/result_updated.json --output outputs/hard_train_quality_final --labels data/bounce_labels_recovered.csv --render
```

Manual labels are used only for scoring after inference. Outputs include the
new result, before/after metrics, image-measurement cache, annotated MP4 and an
HTML review with original-frame plots for remaining misses and unmatched
contacts. `--motion-cache path/to/motion_candidates.json` can replay a cache
from an earlier pass on the same unmodified video. Quality mode performs extra
sequential video passes and optional pose inference; it trades processing time
for measured support. The separate CLI result stores `quality_pass`,
`contact_people` and all active fit flags for reproduction.

Full, uncached replay on the current development clip preserves 732 neural
observations and adds 217 image measurements. Against the same 28 recovered
manual bounce labels, the previous 11 TP / 1 FP / 17 FN becomes
22 TP / 4 FP / 6 FN. Precision is 84.62%, recall 78.57%, F1 81.48% (previous F1
55%). This improvement trades three additional unmatched detections for eleven
recovered bounces; it is not an independent validation result. The six remaining
misses are frames 101, 778, 1052, 2778, 2824 and 2951. Do not alter manual labels
to match the detector. Unmatched events need source/label review, and new video
labels are needed before claiming performance across venues.

Regression checks for the quality pass:

```bash
python -m unittest discover -s tests -p 'test_bounce*.py'
python -m unittest discover -s tests -p test_curved_bounce.py
python -m unittest discover -s tests -p test_motion_recovery.py
python -m unittest discover -s tests -p test_enhance_bounces.py
```

## Web upload: contacts hidden by a player or hand

The batch web pipeline now enables `analyze.occluded_bounce_recovery: true`.
It fits two measured flight legs (at least three neural detections per side)
across a missing interval of at most 0.30 seconds / ten source-frame steps.
The legs can belong to different tracker segments after a short tracker loss,
but the entire window must remain in one accepted scene with consistent geometry.
Predicted samples, frozen intervals and scene cuts cannot supply evidence.

For partial visibility (including an actual detection at contact), a continuous
curved fit can additionally propose `occluded_partial_floor`. It requires at
least seven measured samples, a close match to the measured contact center and
confidence anchors in both legs. A compact, consistent downward-to-upward
impulse must improve substantially on a smooth flight fit. Exact-frame pose must also show a possible occluding player
near the inferred contact. Visible hand/paddle ambiguity is kept as review-only;
a nearby independently observed hit blocks that hypothesis. The system never
inserts a synthetic ball detection in the hidden frame.

The interface shows a yellow `CÓ THỂ CHẠM SÀN — BỊ CHE` cross and review entry
when the contact is plausible but cannot support a binary estimate. Click it to
open the slow-motion replay. These markers are separate `occluded_bounces`, have
`ground_contact: unconfirmed`, and do not increase confirmed bounce counts.
`contact_interval_frames` identifies the interval whose interior was unseen.

Only retained hypotheses with matching visible ball boxes on both sides and
stable court geometry can additionally produce IN/OUT estimates. Their fitted
position carries a larger pixel margin for the occlusion and is labeled
`BỊ CHE (ước lượng)`. This remains an image-space estimate, not confirmation of
a physical floor contact. Complete hiding without adequate observations on both
sides is not recoverable reliably from a single screenshot.

This feature applies to newly analyzed web uploads, not live streaming or old
job results. Reload the application/backend as appropriate and analyze the
video again. Inspect `bounce_v81.gap_audit.occluded_*` and
`meta.occluded_review_count` for diagnostics.

The supplied screenshot was matched to original frame 760 (about 26.84 s) of
the local blue-court clip. A seven-point measured curved fit generates a partial
occlusion hypothesis at that frame. Exact-frame pose flags hand/paddle ambiguity,
so it is published only as a yellow review marker, not as a confirmed bounce or
IN/OUT. `outputs/occlusion_review/screenshot_marked.mp4` is a local example.
This is a verified hypothesis/display path, not an independently labeled accuracy
measurement. Regression coverage includes this measured trajectory, cross-scene
rejection, prediction rejection, observed-hit veto, and uncertain box proxies.

## Web upload: visible IN/OUT floor contacts beyond the boundary

`analyze.rally_bounce_recovery: true` adds the same measured linear/curved impulse
proposals for the court and its visible runoff. Three measured points per leg
and confidence anchors remain required; predictions and scene cuts cannot supply
flight evidence. Existing hand/paddle/airborne checks still run. Outside-only
objects need observed association with the main court during the preceding two
seconds of the same track; this prevents promoting a neighbouring court's ball.
An unverified new outside flight is not published as OUT merely because a fresh
court detector later becomes available.

Geometry now distinguishes the evidence required for IN and OUT. A complete
valid interior is needed to establish IN. A directly measured outer boundary can
establish OUT when all available measurements of that boundary agree that the
contact lies beyond the uncertainty bands. Other hidden sidelines or a missing
kitchen line do not invalidate that particular boundary proof. Missing paint,
conflicting seeds, close calls and uncertain contact regions still withhold a
binary label. Neither the homography nor disappearance alone proves OUT.

If the scheduled court snapshot is missing/stale or has unsupported paint, the
geometry stage can reacquire the court and remeasure paint on the impact frame
itself. Fresh measurements must agree with the accepted main view and cannot
reverse explicit contradictory band votes. `projection_recovery` records this
path and `landing_diagnostics.same_frame_rechecks` counts it.

When matching neural ball boxes disagree only on size, `bounded_proxy` preserves
all plausible box-bottom positions with `contact_bounds_px` and an extra pixel
margin. It does not pick one box size as truth. An IN/OUT decision must remain
stable after that margin is included. Local precision shortcuts are unavailable
for a bounded proxy. Missing, clipped, mismatched or invalid boxes still withhold
contact coordinates.

The web overlay draws a solid green cross/ring for an IN contact estimate and a
solid red cross/ring for an OUT contact estimate at the original event time and
source coordinates. A dashed ring for a trajectory-exit estimate marks LAST
SEEN; it is not a floor-contact cross. A landing outside the camera view cannot
have its actual impact frame/position measured from that video.

A local replay of cached measured flight around frames 3030–3114 of
`validation.mp4`, with renewed pose, box and same-frame paint inference, exports
an IN estimate at 3044 and OUT estimates at 3070, 3087, 3100 and 3109.
`outputs/out_contact_review/actual_in_out_marked.mp4` and `actual_out_analysis.json`
contain the example and evidence. This is a development example, not manually
labeled IN/OUT accuracy or a certified line decision. Old analysis jobs need to
be analyzed again to pick up the new pipeline.

### Hai kết quả IN/OUT và hiển thị bóng

Theo thiết lập người dùng, ứng viên chạm sân đã qua bộ lọc và có vị trí tiếp
xúc nhưng chưa có kết luận đường biên sẽ được tính `1 = IN`. Kết quả OUT đã
được suy luận từ hình học vẫn giữ `2 = OUT`. `decision_method=user_default_in`
lưu nguồn quyết định mặc định; trạng thái bằng chứng chạm đất không bị nâng
thành confirmed. Không tạo điểm chạm từ cú đánh đã bị tạm hoãn hay vị trí
ngoại suy thiếu neo. Giao diện không còn nhãn vàng “Cần xem lại”.

Viền bóng là một vòng tròn mảnh, bán kính tính từ cạnh ngắn bbox detection,
giới hạn 1,5–5 CSS px, mặc định 2,5 px khi chưa có kích thước. Quỹ đạo hiển thị
nối các khoảng nội suy ngắn đã có detection ở hai đầu trong cùng đoạn track;
điểm nội suy vẫn không được dùng làm bằng chứng bóng chạm sân. Khi chạy live,
viền có thể lấy từ phép đo pixel hiện tại để không mất dấu chỉ vì backend
trả detection trễ. Không vẽ viền tại vị trí dự đoán chưa được quan sát.

`ball_model_roi_recovery` bật quét YOLO trong vùng nhỏ gần track khi detection
còn yếu hoặc bị mất. Phép quét này không khởi tạo track bằng heuristic màu.
Nó tốn thêm inference ở frame khó; số frame có detection không phải accuracy.
`display_ball` bổ sung các detection neural đã có nhưng bị tracker bỏ qua khi
chúng tạo thành đoạn chuyển động ngắn, không mơ hồ, trong cùng cảnh. Nó không
thay đổi `ball` dùng suy luận sự kiện. Khoảng không có detection vẫn để trống.

Kiểm tra cục bộ: quét ROI trên 72 frame (30–101) của `hard_train.mp4` không
thêm detection được liên kết (7/72 trước và sau). Mẫu PPA frame 49–72
có 2 frame thêm candidate ROI nhưng vẫn 17/24 frame liên kết trước và sau.
Khôi phục hiển thị trên cache
`diag_model_v2_tracker_v3` thêm 3 điểm đo (5231–5233); đã xem ảnh gốc ở 5232.
Báo cáo nằm trong `outputs/ball_roi_check/`. Đây là kiểm tra phát triển,
không phải số đo precision/recall hay cam kết bám bóng liên tục.

Bộ lọc vợt kiểm tra thêm tư thế trong khoảng 33 ms mỗi phía của ứng viên.
Nếu frame giữa bị mờ, cả trước và sau phải có bằng chứng vị trí ứng viên
nằm gần cổ tay/cẳng tay và cách bàn chân trước khi tạm hoãn. Không nối qua
ranh giới cảnh hoặc đi theo bóng sang một cú đánh sau đó.
