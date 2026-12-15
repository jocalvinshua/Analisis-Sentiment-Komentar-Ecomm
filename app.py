import gradio as gr

def predict(text):
    # Contoh hasil prediksi
    lstm_result = {"Positif": 0.94}

    indobert_result = {"Netral": 0.01}

    cnn_result = {"Negatif": 0.01}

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