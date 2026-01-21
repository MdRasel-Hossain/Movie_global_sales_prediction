import gradio as gr
import pandas as pd
import numpy as np

import pickle
with open('global_sales_prediction.pkl', 'rb') as file:
    model = pickle.load(file)

# Main logic
def predict_sales(Platform, Genre, Publisher, NA_Sales, EU_Sales, JP_Sales, Other_Sales, Year):
    current_year = 2025
    Game_Age = current_year - int(Year)

    input_df = pd.DataFrame({
        'NA_Sales': [NA_Sales],
        'EU_Sales': [EU_Sales],
        'JP_Sales': [JP_Sales],
        'Other_Sales': [Other_Sales],
        'Game_Age': [Game_Age],
        'Platform': [Platform],
        'Genre': [Genre],
        'Publisher': [Publisher]
    })
    
    prediction = model.predict(input_df)[0]
    
    #clipping
    return round(float(prediction), 2)

inputs = [
    gr.Dropdown(["Wii", "NES", "GB", "DS", "PS4", "X360"], label="Platform"),
    gr.Dropdown(["Sports", "Platform", "Racing", "Role-Playing", "Puzzle", "Shooter"], label="Genre"),
    gr.Dropdown(["Nintendo", "Sony", "Microsoft", "EA", "Ubisoft"], label="Publisher"),
    gr.Number(label="NA_Sales"),
    gr.Number(label="EU_Sales"),
    gr.Number(label="JP_Sales"),
    gr.Number(label="Other_Sales"),
    gr.Number(label="Year", value=2008)
]


app = gr.Interface(
    fn=predict_sales,
    inputs=inputs,
    outputs=gr.Number(label="Predicted Global Sales"),
    title="Video Game Global Sales Predictor",
    description="Predict global video game sales using a trained ML model."
)

app.launch(share = True)
    
