# Detecting changes of ends from player appearance

The [research classifier](../../analysis/side_switch_player_change.py) recovered
seven extra marked switches and retained all six found by the web model on seven
recordings from four source groups excluded from switch fitting. False alarms
fell from ten to two. This report describes the original offline prototype.
The [Android implementation](../../android/README.md#automatic-team-switches)
uses a smaller CPU detector with a different threshold. The web detector
and contact tracker are unchanged.

## Automatic replay

Both detectors used the same 247 automatically predicted rally windows.
The web baseline ran the production candidate generator, 34 features and decoder
on desktop proxy frames. Predictions used full-frame video and available audio.
Neither detector received the side schedule, player names, setup anchors or
reference rallies. All three beach matches came from one tournament.

| Seven recordings | Found / 14 | False calls | Misses | Precision | Recall | Event F1 | Wrong side / 232 rallies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current web model | 6 | 10 | 8 | 37.5% | 42.9% | 40.0% | 57 |
| Web model restricted to eligible player gaps | 6 | 6 | 8 | 50.0% | 42.9% | 46.2% | 65 |
| Team appearance only | 12 | 5 | 2 | 70.6% | 85.7% | 77.4% | 45 |
| Team and individual appearance | 13 | 2 | 1 | 86.7% | 92.9% | 89.7% | 7 |

Restricting the old decoder to the same gaps removed four false calls. The
player model removed four more and recovered seven switches. Five of seven
games had every event correct, up from one. The three games without switches
went from five false calls to zero.

| Surface | Games | Markers | Web found | Web false calls | Player found | Player false calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grass | 2 | 4 | 1 | 4 | 4 | 0 |
| Beach | 3 | 10 | 5 | 5 | 9 | 2 |
| Indoor | 2 | 0 | 0 | 1 | 0 | 0 |

The [standard matcher](../../analysis/side_switch_full_video.py) pairs a
proposal with one marker in its inter-rally gap, allowing four seconds at either
end. Strict containment gave identical counts here. The model reports the gap
midpoint. Only eight of the 13 matched midpoints were within four seconds of a
marker. The median absolute difference was 1.63 seconds. Use proposals to
assign sides during play, with separate review for precise crossing times.

The side check starts both systems on the correct end and toggles on each
predicted midpoint. It compares the resulting side at every reference rally
midpoint against the original setup schedule. This measures accumulated errors.
It assumes the initial orientation is known. Reference windows and ignored
intervals were used for scoring, with proposals anchored in ignored time excluded.

## Error review

- A ball knocked the camera down. The view showed sand before returning to
  the same pair. A false switch put seven later rallies on the wrong side.
- In the other disputed gap, the players visibly passed one another at the
  predicted midpoint, about eight seconds before the recorded marker. The
  matcher counted one false call and one miss. The subsequent reference rallies
  all had the correct side. The labels and reported counts were left intact.
- With supplied rally windows, the player model scored 14/14 with zero false
  calls, versus 6/14 with three false calls for the web model. This is a
  diagnostic using curated inputs. The difference highlights sensitivity to
  extra rally boundaries during interruptions.

## Training and scope

Seven development games from six source groups supplied 18 distinct switch
markers. Each game contributed automatic and supplied rally windows, giving
555 eligible gap examples. The two views share labels. During development, three
grouped folds kept recordings from one source together. The final candidate
matched 18/18 with no false calls on automatic development replay. This number
was used for selection. One development recording was in the web model's fit.

The comparison recordings were excluded from fitting. An initial team-only
replay exposed false alarms that motivated the individual matching experiment.
The second feature set was chosen on grouped development results before its
replay. These are reused research recordings. A fresh, independently reviewed
sample is needed to estimate accuracy on new customers' footage. Two recordings
in the comparison were available to earlier upstream model work. Omitting
that pair leaves five games with 9/10 switches found and two false calls,
versus 5/10 and ten false calls for the web model.

An eighth eligible game shared a source with training. Including it gives
17/18 with two false calls, versus 7/18 and ten false calls. A separate
inference-only indoor sixes clip produced three player-model proposals and
was excluded from accuracy totals. No protected test footage was used.
There are no positive indoor events in the seven-game comparison.

## How to reproduce the model

1. Use the unassigned dual-view person detector outputs before contact tracking.
   The tracker reads the side schedule, so using its identities would leak the
   answer. Start at time zero, use 960 by 540 coordinates and pass aligned
   unassigned boxes and 32 by 16 BGR person crops. Use the same two-stage crop
   resize as the [contact pipeline](../../analysis/contact_tracking_predict.py).
2. Sample two frames per second. Estimate near-court likelihood from foot height
   in the image and apparent player height. Compare anonymous clothing descriptors
   to 256 or fewer examples sampled from the game. Pool them per rally with three
   seconds of context on either side.
3. Consider up to four rallies before and after each gap. Estimate the two groups
   from the surrounding rallies, then check whether the adjacent rallies agree.
   Independently compare each adjacent player's best appearance match on either
   side of the gap. Two individual-match features complement six team features.
   There must be at least two observed rallies on each side. First and last gaps,
   changes inside merged rallies and sparse detections can be missed.
4. Call `fit_player_change` with one `TrainingGame` per window set, using the
   canonical recording index, reviewed markers in seconds and eligible gap rows.
   Use only authorized development recordings and exclude ignored anchors from
   fitting. The model uses weighted logistic regression with L2 of 0.05, class
   balance exponent 0.5 and decision threshold 0.5. Keep the two views of a game
   in the same fold. The score is a ranking signal, without probability calibration.

Run inference with NumPy, OpenCV and SciPy using the saved classifier dictionary.

```python
from analysis.side_switch_player_change import FEATURES, player_gaps, predict_player_changes
from analysis.side_switch_v6 import V6Model

model = V6Model.from_dict(classifier, expected_names=FEATURES)
gaps = player_gaps(boxes, crops, rallies_seconds, sample_hz=10)
changes = predict_player_changes(model, gaps)
```

The model uses future rallies and a recording-wide appearance gallery. The
Android follow-up replaced the two views with one small color and motion
detector running at 2 Hz. It uses a detection threshold of 0.38 and a switch
threshold of 0.35. On the same seven research games it retained 13 matched
events, with one false call and one miss. Given the correct starting side,
all 232 scored rally midpoints had the correct side. This was a replay of
previously examined footage. Power use, similar outfits, camera disruptions
and true indoor changes of ends still merit testing on independent games.
