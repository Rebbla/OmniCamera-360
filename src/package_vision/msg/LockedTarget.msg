# Primary locked block target for robot orientation / approach control.
# When locked == false, no target is currently locked (track_id = -1).
# When locked == true and coasting == true, target is temporarily held across brief occlusion/motion blur.
std_msgs/Header header
bool locked
bool coasting
int32 track_id
int32 class_id
string class_name
float32 confidence
BBoxPx bbox_px
float32 u_px
float32 v_px
# Horizontal offset from frame center (u_px - image_width / 2.0): negative = left, positive = right
float32 center_offset_x_px
# Normalized horizontal offset in [-1.0 .. +1.0]
float32 center_offset_x_norm
float32 area_ratio
