import gradio as gr
from inference import warmup, predict_all

warmup()

def predict(text):
    lstm_result, indobert_result, cnn_result = predict_all(text)

    return lstm_result, indobert_result, cnn_result


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(
        label="Input Text",
        placeholder="Masukkan kalimat..."
    ),
    outputs=[
        gr.Label(label="LSTM Prediction"),
        gr.Label(label="IndoBERT P1 Prediction"),
        gr.Label(label="CNN-BiLSTM Prediction")
    ],
    title="Sentiment Analysis",
    description="Perbandingan hasil prediksi tiga model sentiment analysis."
)

demo.launch()