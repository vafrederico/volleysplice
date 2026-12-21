# Volleyball interaction labels v1

Use a shared recording index and a separate immutable run ID for each model, effort,
prompt and evidence revision. Store the frame count, width, height and rational frame
rate in the recording index. Record the survey stride, requested geometry frames,
actual review coverage and human validation status. A full survey means the reviewer
saw all the survey samples. It makes no completeness claim about the touches.

Each run has its own metadata, frame observations and contacts. The two data streams
are UTF-8 JSON Lines, sorted by zero-based source frame. Keep the source frame as
the join key. On constant-rate video its presentation time in seconds is the frame
number times the rate denominator divided by the rate numerator. For variable-rate
input save individual presentation timestamps before using these records.

## Frame observations

Each line has a frame number and an objects map keyed by track ID. Reserve B for the
primary ball. Use run-local player IDs and document how they map across runs before
comparing identities. A track has kind, visibility, confidence, boxXYXY and centerXY.

Use visible pixel edges in the native, display-oriented frame. Origin is top left,
x grows right and y grows down. A box is [left, top, right, bottom] with exclusive
right and bottom edges. The center is the exact midpoint of the box, which can lie
between pixels. This is neither an anatomical landmark nor an estimate of unseen
body extent. Use partial for occlusion and clipped for truncation at the frame edge.
For fully_occluded, out_of_frame and indeterminate, both geometry fields are null.
A missing frame is unsampled. Never create a negative or interpolate across it
implicitly. Keep tracked and interpolated estimates in distinct streams with method
and source observations recorded.

## Contacts

Each candidate carries frame, group, actor, action, technique, confidence and
uncertaintyFrames. Group is a run-local proposed rally number, nullable if ungrouped.
The actor is a player track ID or null. The uncertainty is an estimated symmetric
radius in frames, independent of classification confidence. An input with supplied
contact frames belongs in a separate stream, omitting group and uncertainty when
neither was requested. Never score those times as detections.

- Actions are serve, receive, set, attack, dump, defense, freeball, block, other and
  unknown. Receive is the first touch after an opposing serve. Defense includes digs.
  A dump is an intentional setter return. A freeball is a nonattacking send-over.
- Techniques are bump, hands, swing, tip, onehand, foot, body, other and unknown.
  Use bump for a forearm platform and hands for an overhead hand pass or set.
  A hand set combines set with hands. A defensive hand pass combines defense with hands.
- Confidence is high, medium or low. Null denotes no confidence supplied. Unknown
  technique differs from an observed technique outside the vocabulary.

## Import and comparison

The Python [importer](../../analysis/interaction_labels.py) accepts compact model output.
Frame rows start with the integer frame then one token per roster member and ball.
Tokens use ID, coordinates and flag separated by colons. Coordinates are comma-separated.
Flags h, m, l indicate visible boxes with confidence. Flags p and c mean partial and
clipped. Use a question mark for unavailable coordinates with o, x or u for outside,
fully occluded or indeterminate. Contact rows group space-separated tokens by rally.
Each token contains frame, actor, action, technique, confidence and uncertainty in
that order separated by commas. Use a question mark for an unknown actor.

Match events chronologically one to one within a declared tolerance. Maximize the
number of time matches, then minimize their total absolute error, before comparing
any classes. Report unmatched counts too. For geometry, report availability alongside
IoU and center distance on jointly localized objects. Compare like coverage. Agreement
between models or against a model-generated reference does not establish accuracy.
Keep every run unverified until human review includes missed plays and false positives.
