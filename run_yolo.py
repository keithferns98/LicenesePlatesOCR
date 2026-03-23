from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# from roboflow import Roboflow
# rf = Roboflow(api_key=robo_key)
# project = rf.workspace("arvind-kumar-wjygd").project("anpr2-syxl7")
# version = project.version(8)
# dataset = version.download("yolo26")

tuned_model = model.train(data = "ANPR2-8/data.yaml",
            epochs = 120,
            device = "cuda:0",
            batch = 16,
            plots = True,
            task = "detect",
            workers = 0,
            project="experiments/license_plate",   # main directory
            name="yolov26_run2" )

results = tuned_model.predict(
    source="ANPR2-8/valid/images/61bO6Qj1V6L_jpg.rf.0f5dff9adb9ddce2cb4f8c2801ffe3dd.jpg",
    conf=0.05,
    save=True,
    max_det =1,
    project="./runs",   # forces local folder
    name="predict"
)