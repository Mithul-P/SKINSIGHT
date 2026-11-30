import os
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse
from agents import build_skinsight_app

app = FastAPI(title="SkinSight Multi-Agent Web App")
skinsight_pipeline = build_skinsight_app()


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>SkinSight - Multi-Agent AI Triage</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; background: #f4f7f6; color: #333; }
            .container { max-width: 700px; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 10px rgba(0,0,0,0.1); }
            h1 { color: #2c3e50; }
            label { font-weight: bold; display: block; margin-top: 15px; }
            input[type="number"], input[type="file"] { margin-top: 5px; width: 100%; padding: 8px; }
            .checkbox-group { margin-top: 10px; }
            button { margin-top: 20px; padding: 12px 20px; background: #27ae60; color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
            button:hover { background: #219150; }
            pre { background: #282c34; color: #abb2bf; padding: 15px; border-radius: 5px; white-space: pre-wrap; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>SkinSight: Multi-Agent Dermatology Triage</h1>
            <p><em>SDG 3: Good Health &amp; Well-Being &mdash; Screening Aid (Not Diagnostic)</em></p>
            <form action="/analyze" method="post" enctype="multipart/form-data">
                <label>Upload Lesion Photo:</label>
                <input type="file" name="file" required>

                <label>Estimated Lesion Diameter (mm):</label>
                <input type="number" step="0.1" name="diameter_mm" value="6.5" required>

                <div class="checkbox-group">
                    <label>Symptoms:</label>
                    <input type="checkbox" name="bleeding" value="true"> Bleeding or won't heal<br>
                    <input type="checkbox" name="rapid_change" value="true"> Rapid change in past month<br>
                    <input type="checkbox" name="pain" value="true"> Persistent itching or pain
                </div>

                <button type="submit">Run Multi-Agent Pipeline</button>
            </form>
        </div>
    </body>
    </html>
    """


@app.post("/analyze", response_class=HTMLResponse)
async def analyze_lesion(
    file: UploadFile = File(...),
    diameter_mm: float = Form(...),
    bleeding: bool = Form(False),
    rapid_change: bool = Form(False),
    pain: bool = Form(False)
):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as f:
        f.write(await file.read())

    state_input = {
        "image_path": temp_path,
        "diameter_mm": diameter_mm,
        "symptoms": {
            "bleeding_wont_heal": bleeding,
            "rapid_change": rapid_change,
            "persistent_itching_pain": pain
        },
        "retry_count": 0
    }

    try:
        output = skinsight_pipeline.invoke(state_input)
        report = output.get('final_report', 'Processing Failed')
    except Exception as exc:
        report = (
            f"ERROR: {exc}\n\n"
            "Most likely cause: GOOGLE_API_KEY is not set in this environment. "
            "Set it before starting the server, e.g.\n"
            "  export GOOGLE_API_KEY=\"your_gemini_api_key\"  (Mac/Linux)\n"
            "  $env:GOOGLE_API_KEY=\"your_gemini_api_key\"     (PowerShell)"
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    report_html = f"""
    <html>
    <head><title>SkinSight Results</title></head>
    <body style="font-family: Arial; margin: 40px; background: #f4f7f6;">
        <div style="max-width: 700px; background: white; padding: 30px; border-radius: 10px;">
            <h2>Multi-Agent Pipeline Results</h2>
            <pre>{report}</pre>
            <a href="/">&larr; Analyze Another Image</a>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=report_html)
