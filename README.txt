AI 375 | Assignment 2 | VisDrone small-object detection
Primary workflow: open AI375_VisDrone.ipynb in Google Colab with a T4 GPU and run all cells.

For the alternative script workflow, use Python 3.13 in a fresh workspace. Run commands from the source directory.
python -m pip install -r requirements.txt
Download the DET train, validation and labeled test-dev archives from
https://github.com/VisDrone/VisDrone-Dataset and extract under raw/.
Each VisDrone2019-DET-{train,val,test-dev} folder needs images/ and annotations/.
python prepare.py --limits 1200 150 200
python experiment.py
python demo.py LIVE_STREAM_URL

Use an authorized live video source showing relevant traffic. A numeric source
selects a local camera only if you explicitly choose to use it. Inspect the
18-second recording for readable labels and correct detections before use.
The recorder samples the latest processed frame at 20 FPS for playback.
The overlay gives inverse processing time, not the camera frame rate.

The run used the following subset command
python prepare.py --limits 1200 150 200
in a fresh directory. Zero selects all images for that split.
Report actual sizes from data/manifest.json. Seed 375 controls sampling and
training. Boxes are clipped to image bounds and normalized to YOLO xywh.
Pedestrian and people map to person. Bicycle, car, motor, bus and truck
map to bicycle, car, motorcycle, bus and truck. Van, tricycle, awning-tricycle,
others and ignored annotations are omitted. Predictions on ignored regions can
count as false positives. These are shared-class metrics, not official scores.

Both models use YOLOv8n at 640 square, batch-one inference, NMS IoU 0.70,
up to 500 predictions, score floor 0.001. Only the training split updates
weights. Validation fitness selects best.pt. AdamW, initial LR 0.001, batch 8,
10 epochs. See results/fit/args.yaml and results/environment.txt after running.
Use fresh results and data directories for each independent experiment.

Precision and recall are micro averages at confidence 0.25 and IoU 0.50.
AP uses 101 interpolated recall points per represented class at IoU 0.50
and across 0.50 through 0.95 in 0.05 steps. Matching is greedy by confidence.
Small means original box area below 1024 pixels. Crowded means at least 30
retained objects per image. Confidence is averaged over true positives.
Latency is mean forward inference after warmup, excluding preprocessing and
NMS. FPS is 1000 / mean milliseconds. JSON rows are x1,y1,x2,y2,class,score.
Five examples are the first five test filenames in lexical order.
See results/comparison.csv, comparison.png, numbered JPEGs, fit/results.svg,
fit/results.csv, best.pt and demo.mp4 after successful execution.


Colab run | Python 3.13.18, PyTorch 2.14.1+cu130, Tesla T4, Ultralytics 8.4.249.
Training used 1,200 images, validation used 150 and test-dev used 200.
The notebook downloads the DET archives from the Ultralytics asset mirror.
Start with a fresh T4 runtime. Run all and save the exported ZIP. The notebook
regenerates the loss chart from fit/results.csv and displays matched examples.
Use manifest.json to check filenames. Run_Outputs.zip contains predictions,
training logs and plots. Detection_Examples.zip contains 15 original outputs.
For inference on a live source, place best.pt in results/ when using scripts.
A local camera index will not access your laptop camera from a hosted Colab VM.
The optional Colab demo accepts a live stream URL and requires manual enabling.
Repository https://github.com/alishayan378/VisDrone-YOLOv8
