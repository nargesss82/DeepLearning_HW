import cv2
from ultralytics import solutions

# مسیر مدل
MODEL_PATH = "code/best.pt"

# خط شمارش
POINT_A = (480, 0)
POINT_B = (480, 720)

counter = solutions.ObjectCounter(
    model=MODEL_PATH,
    region=[POINT_A, POINT_B],
    classes=[0],
    conf=0.45,
    iou=0.5,
    show=True,
    line_width=3,
    show_in=True,
    show_out=True
)

# ویدیو ورودی — مسیر را تغییر بده
VIDEO_PATH = "./Product_Counting.mp4"
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("Error: Cannot open video!")
    exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# خروجی
writer = cv2.VideoWriter(
    "output_desktop.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = counter(frame)
    output = results.plot_im

    cv2.line(output, POINT_A, POINT_B, (0, 0, 255), 4)

    writer.write(output)

    # 🔥 نمایش روی صفحه (ویندوز/لینوکس/مک)
    cv2.imshow("Object Counter", output)

    # خروج با کلید Q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
writer.release()
cv2.destroyAllWindows()

print("Video processing finished!")
print(f"IN Count:  {counter.in_count}")
print(f"OUT Count: {counter.out_count}")
