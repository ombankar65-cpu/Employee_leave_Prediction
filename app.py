from flask import Flask, request, render_template_string
import numpy as np
import pickle

app = Flask(__name__)

# Load the logistic regression model
MODEL_PATH = "logistic_model.pkl"
try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

# HTML Template with Embedded CSS styling
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Employee Prediction Portal</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
            --card-bg: rgba(255, 255, 255, 0.05);
            --card-border: rgba(255, 255, 255, 0.1);
            --accent-color: #6366f1;
            --accent-hover: #4f46e5;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --input-bg: rgba(15, 23, 42, 0.6);
            --input-border: rgba(255, 255, 255, 0.15);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', sans-serif;
        }

        body {
            background: var(--bg-gradient);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
        }

        .container {
            width: 100%;
            max-width: 800px;
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--card-border);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        }

        .header {
            text-align: center;
            margin-bottom: 2rem;
        }

        .header h1 {
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            background: linear-gradient(to right, #818cf8, #c084fc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }

        .header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 1.25rem;
        }

        .form-group {
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
        }

        .form-group label {
            font-size: 0.85rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .form-control {
            background: var(--input-bg);
            border: 1px solid var(--input-border);
            color: var(--text-main);
            padding: 0.75rem 1rem;
            border-radius: 12px;
            font-size: 0.95rem;
            outline: none;
            transition: all 0.2s ease;
        }

        .form-control:focus {
            border-color: var(--accent-color);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
        }

        select.form-control {
            appearance: none;
            cursor: pointer;
        }

        .btn-submit {
            grid-column: 1 / -1;
            margin-top: 1rem;
            background: var(--accent-color);
            color: #ffffff;
            font-weight: 600;
            padding: 1rem;
            border: none;
            border-radius: 12px;
            font-size: 1rem;
            cursor: pointer;
            transition: background 0.2s ease, transform 0.1s ease;
            box-shadow: 0 10px 15px -3px rgba(99, 102, 241, 0.3);
        }

        .btn-submit:hover {
            background: var(--accent-hover);
            transform: translateY(-1px);
        }

        .btn-submit:active {
            transform: translateY(0);
        }

        .result-card {
            margin-top: 2rem;
            padding: 1.5rem;
            border-radius: 16px;
            text-align: center;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            animation: fadeIn 0.4s ease-out;
        }

        .result-card h2 {
            font-size: 1.25rem;
            color: #38bdf8;
            margin-bottom: 0.25rem;
        }

        .result-card p {
            font-size: 1.1rem;
            font-weight: 600;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>

    <div class="container">
        <div class="header">
            <h1>Employee Predictor</h1>
            <p>Enter feature parameters below to predict classification target</p>
        </div>

        <form action="/predict" method="POST" class="form-grid">
            <div class="form-group">
                <label for="Education">Education Level</label>
                <select name="Education" id="Education" class="form-control" required>
                    <option value="0">Bachelors</option>
                    <option value="1">Masters</option>
                    <option value="2">PHD</option>
                </select>
            </div>

            <div class="form-group">
                <label for="JoiningYear">Joining Year</label>
                <input type="number" name="JoiningYear" id="JoiningYear" class="form-control" placeholder="e.g. 2017" min="2000" max="2030" required>
            </div>

            <div class="form-group">
                <label for="City">City</label>
                <select name="City" id="City" class="form-control" required>
                    <option value="0">Bangalore</option>
                    <option value="1">Pune</option>
                    <option value="2">New Delhi</option>
                </select>
            </div>

            <div class="form-group">
                <label for="PaymentTier">Payment Tier</label>
                <select name="PaymentTier" id="PaymentTier" class="form-control" required>
                    <option value="1">Tier 1</option>
                    <option value="2">Tier 2</option>
                    <option value="3">Tier 3</option>
                </select>
            </div>

            <div class="form-group">
                <label for="Age">Age</label>
                <input type="number" name="Age" id="Age" class="form-control" placeholder="e.g. 28" min="18" max="70" required>
            </div>

            <div class="form-group">
                <label for="Gender">Gender</label>
                <select name="Gender" id="Gender" class="form-control" required>
                    <option value="0">Male</option>
                    <option value="1">Female</option>
                </select>
            </div>

            <div class="form-group">
                <label for="EverBenched">Ever Benched</label>
                <select name="EverBenched" id="EverBenched" class="form-control" required>
                    <option value="0">No</option>
                    <option value="1">Yes</option>
                </select>
            </div>

            <div class="form-group">
                <label for="ExperienceInCurrentDomain">Domain Experience (Years)</label>
                <input type="number" name="ExperienceInCurrentDomain" id="ExperienceInCurrentDomain" class="form-control" placeholder="e.g. 3" min="0" max="20" required>
            </div>

            <button type="submit" class="btn-submit">Run Prediction</button>
        </form>

        {% if prediction_text %}
        <div class="result-card">
            <h2>Prediction Result</h2>
            <p>{{ prediction_text }}</p>
        </div>
        {% endif %}
    </div>

</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template_string(HTML_TEMPLATE, prediction_text="Error: Model file not loaded properly.")

    try:
        # Extract features in the exact required order
        features = [
            int(request.form["Education"]),
            int(request.form["JoiningYear"]),
            int(request.form["City"]),
            int(request.form["PaymentTier"]),
            int(request.form["Age"]),
            int(request.form["Gender"]),
            int(request.form["EverBenched"]),
            int(request.form["ExperienceInCurrentDomain"])
        ]
        
        final_features = np.array([features])
        prediction = model.predict(final_features)[0]
        
        return render_template_string(
            HTML_TEMPLATE, 
            prediction_text=f"Predicted Class Output: {prediction}"
        )
    except Exception as e:
        return render_template_string(HTML_TEMPLATE, prediction_text=f"Error in prediction: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)
