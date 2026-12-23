"""Download a Roboflow dataset in YOLOv8 format into ./dataset."""
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
project.version(1).download("yolov8", location="dataset")
