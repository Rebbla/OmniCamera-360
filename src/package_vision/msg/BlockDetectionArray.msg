# Per-frame list of block detections with source image header.
# Published with an empty detections array when a valid image has no objects.
std_msgs/Header header
uint32 image_width
uint32 image_height
int32 locked_track_id
BlockDetection[] detections
