Classroom object detection data

1,300 images with 38,031 valid head boxes. One class: head, ID 0.
Classroom images: 700 training, 150 validation, 150 test.
General scene images: 240 training, 60 validation.

A box covers the whole visible head, including side and back views. It is not
a face-only or whole-person box. Use the same annotation standard in the app.

images/, labels/, and annotations_voc/ have matching group/split paths.
Match an image and its TXT/XML file by their common file stem.
YOLO label lines: class_id x_center y_center width height.
Coordinates are normalized by the original image width and height.
XML and boxes_pixels.csv contain the corresponding pixel coordinates.

data_classroom.yaml: classroom training, validation and test.
data_mixed.yaml: classroom plus general training, with the same classroom
validation and test sets.
data_general.yaml: general training and validation for preparation of a
starting head detector under the instructor's direction.
Set path in the selected YAML file to the absolute dataset directory.

split_manifest.csv lists the image, group, split, size and head count.
dataset_stats.json summarizes the split sizes and valid boxes.
Images retain their resolution and decoded pixels. XML annotations use the
same valid boxes as the supplied YOLO labels.

Keep validation and test images out of training. Do not choose training
settings using test results. Splits are at image level and do not guarantee
independent classrooms or videos. Inspect annotation quality before training.

Use these materials only for the assigned academic project. Do not redistribute
the image collection publicly or use it commercially.
No model weights are included. Use only instructor-approved starting weights.
