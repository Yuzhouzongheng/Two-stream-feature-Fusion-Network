import cv2
import av
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

from config import CLASS_NAMES, SEG_WEIGHT_PATH, REC_WEIGHT_PATH
from inference import GestureRecognizer


st.set_page_config(
    page_title="双流融合手势识别系统",
    page_icon="✋",
    layout="wide"
)

st.title("双流融合手势识别系统")
st.caption("静态图片识别 + 浏览器摄像头实时识别")


@st.cache_resource
def load_recognizer(seg_path, rec_path):
    return GestureRecognizer(
        seg_weight_path=seg_path,
        rec_weight_path=rec_path
    )


with st.sidebar:
    st.header("模型权重")
    seg_path = st.text_input("分割模型权重", str(SEG_WEIGHT_PATH))
    rec_path = st.text_input("识别模型权重", str(REC_WEIGHT_PATH))
    st.write("类别：", ", ".join(CLASS_NAMES))

    st.header("系统模式")
    mode = st.radio(
        "请选择识别模式",
        ["静态图片识别", "摄像头实时识别"]
    )

    st.header("显示设置")
    draw_keypoints = st.checkbox("显示关键点骨架", value=True)
    mirror = st.checkbox("摄像头画面镜像", value=True)


try:
    recognizer = load_recognizer(seg_path, rec_path)
except Exception as exc:
    st.error(f"模型加载失败：{exc}")
    st.warning("请确认权重文件路径正确，并确认 hand_landmarker.task 文件存在。")
    st.stop()


# 静态图片识别
if mode == "静态图片识别":
    st.subheader("静态手势识别")

    uploaded = st.file_uploader(
        "上传一张手势图片",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded is None:
        st.info("请上传图片开始识别。")
        st.stop()

    image = Image.open(uploaded).convert("RGB")
    image_rgb = np.array(image)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    result = recognizer.predict_rgb(image_rgb)

    annotated_bgr = image_bgr.copy()
    if draw_keypoints:
        annotated_bgr = recognizer.keypoint_extractor.draw(
            annotated_bgr,
            result.get("mp_results")
        )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("原图")
        st.image(image_rgb, use_container_width=True)

    with col2:
        st.subheader("关键点可视化")
        st.image(annotated_rgb, use_container_width=True)

    st.divider()

    if not result["ok"]:
        st.error(result["message"])
    else:
        st.success(
            f"识别结果：{result['label']}  |  置信度：{result['confidence']:.4f}"
        )

        prob_df = pd.DataFrame({
            "类别": CLASS_NAMES,
            "概率": result["probabilities"]
        })

        st.bar_chart(prob_df.set_index("类别"))
        st.dataframe(prob_df, use_container_width=True)


# 摄像头实时识别
elif mode == "摄像头实时识别":
    st.subheader("摄像头实时手势识别")
    st.info("点击 START 后，请允许浏览器访问摄像头。")

    class GestureVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.recognizer = recognizer
            self.draw_keypoints = draw_keypoints
            self.mirror = mirror

        def recv(self, frame):
            img_bgr = frame.to_ndarray(format="bgr24")

            if self.mirror:
                img_bgr = cv2.flip(img_bgr, 1)

            result = self.recognizer.predict_bgr(img_bgr)

            if self.draw_keypoints:
                img_bgr = self.recognizer.keypoint_extractor.draw(
                    img_bgr,
                    result.get("mp_results")
                )

            if result["ok"]:
                text = f"Gesture: {result['label']}  Conf: {result['confidence']:.2f}"
                color = (0, 255, 0)
            else:
                text = "No hand detected"
                color = (0, 0, 255)

            cv2.rectangle(
                img_bgr,
                (10, 10),
                (580, 70),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                img_bgr,
                text,
                (25, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                color,
                2,
                cv2.LINE_AA
            )

            return av.VideoFrame.from_ndarray(img_bgr, format="bgr24")

    rtc_configuration = RTCConfiguration(
        {
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        }
    )

    webrtc_streamer(
        key="gesture-camera-integrated",
        video_processor_factory=GestureVideoProcessor,
        rtc_configuration=rtc_configuration,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )