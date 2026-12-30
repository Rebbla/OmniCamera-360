# Single detected block observation in source frame pixel coordinates.
# Coordinates use top-left origin: u_px increases to the right, v_px downward.
int32 class_id
string class_name
int32 original_class_id
string original_class_name
float32 confidence
BBoxPx bbox_px
float32 u_px
float32 v_px
# "mask" when centroid comes from segmentation mask moments, "bbox" on fallback.
string centroid_source
float32 red_ratio
float32 blue_ratio
bool relabeled
int32 track_id
bool is_locked
float32 solidity
float32 rectangularity
