# Data

Swimmers are de-identified (S01-S49). Four of the 53 recorded videos were excluded before the analysis (see the
manuscript's Methods), leaving 49 swimmers (26 developing, 23 competitive).

| File | Content |
|---|---|
| `labels_mapped.xlsx` | `index_num` (0-48, i.e. swimmer S01-S49) and `label`, the proficiency rank 0-4. Ranks 0-2 are **Developing**, ranks 3-4 **Competitive**. |
| `angles/<angle>.csv` | One row per swimmer (`swimmer_id` S01-S49), columns `t00`-`t99`: the swimmer's averaged, time-normalised stroke cycle (100 timestamps, 0 = hand entry). Angles in degrees. |

The 13 angles are six projected joint angles (shoulder, elbow, wrist, hip, knee, ankle) and seven projected segment angles
relative to the horizontal (hand, forearm, upperarm, torso, thigh, shank, foot). They are two-dimensional projections from
a side-view video, computed from pose-estimation keypoints.

An empty cell means that the keypoint was not visible (mainly during the recovery phase, when the arm is out of the
water). The code sets empty cells to 0 before the analysis.
