"""
Generate a detailed beginner-friendly PDF guide for the Hyderabad House Price Prediction project.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer


SECTIONS = [
    (
        "Hyderabad House Price Prediction - Detailed Project Guide",
        "This guide explains the complete project in simple language but in much greater detail than a short README. "
        "It is written so that a beginner can understand how the project was built step by step and how every file and technology is connected.",
        True,
    ),
    (
        "1. What this project is trying to do",
        "This project predicts the price of a residential property in Hyderabad, India. "
        "The user enters property features such as location, area, number of bedrooms, number of bathrooms, age of property, parking, and furnishing status. "
        "The system then estimates the expected price in lakhs using a trained Machine Learning model.",
        False,
    ),
    (
        "2. The core idea in very simple words",
        "Think of this project like a smart student who studied many example houses and learned pricing patterns. "
        "After studying, that student can estimate the price of a new house. "
        "This is exactly what the model does. "
        "It learns from examples and then predicts for new input.",
        False,
    ),
    (
        "3. Main stages of the full project",
        "The full flow is: define Hyderabad locations, generate housing data, clean and prepare the data, train multiple ML models, compare their performance, save the best model, evaluate with metrics and charts, build a backend API, and connect everything to a professional web interface.",
        False,
    ),
    (
        "4. Why this project is stronger than a simple notebook",
        "Many beginner projects stop after model training inside a notebook. "
        "This project goes further. "
        "It includes data creation, preprocessing, model comparison, saved artifacts, prediction logic, frontend, backend, and deployment preparation. "
        "That makes it closer to a real-world ML product pipeline.",
        False,
    ),
    (
        "5. Project folder overview",
        "The root project folder contains Python scripts, generated artifacts, frontend files, backend files, and deployment files. "
        "Each part has a clear role. "
        "That structure is important because a clean project is easier to understand, maintain, present, and deploy.",
        False,
    ),
    (
        "6. File: hyderabad_locations.py",
        "This file is the master catalog of Hyderabad localities. "
        "It stores the full list of supported areas and also groups them into rough market categories such as premium, high-demand, balanced, and growth areas. "
        "These groups help the synthetic data generator assign realistic base pricing logic. "
        "This file is very important because location is one of the most influential factors in house pricing.",
        False,
    ),
    (
        "7. Why hyderabad_locations.py is a smart design choice",
        "If location names were written separately in the dataset script, preprocessing code, prediction logic, and UI, the project would become inconsistent. "
        "A master location file avoids that problem. "
        "The same Hyderabad area list is reused everywhere, so the frontend, backend, preprocessing, and model metadata all stay synchronized.",
        False,
    ),
    (
        "8. File: generate_dataset.py",
        "This file creates the synthetic Hyderabad housing dataset. "
        "The project does not depend on an external downloaded dataset, so this script generates realistic rows programmatically. "
        "Each row represents one house with location, area, BHK, bathrooms, floor, age, parking, furnishing status, and final price in lakhs.",
        False,
    ),
    (
        "9. What generate_dataset.py does internally",
        "It samples localities from the Hyderabad master list, chooses realistic values for size and house configuration, assigns location-based price rates, adds premiums and discounts based on house features, adds some market noise, and finally produces a target price. "
        "It also intentionally creates a small number of missing values and outliers so the preprocessing stage has a real purpose.",
        False,
    ),
    (
        "10. Why synthetic data was used",
        "Synthetic data makes the project self-contained and easy to run. "
        "You do not need to depend on paid APIs, unavailable datasets, or private data sources. "
        "It also lets the project encode Hyderabad-specific logic, such as premium zones and emerging corridors, while still remaining reproducible.",
        False,
    ),
    (
        "11. Folder: data/",
        "This folder stores the generated dataset file, usually hyderabad_house_data.csv. "
        "This CSV is the raw training source for the Machine Learning pipeline. "
        "Keeping it in a separate folder is good project organization because it separates data artifacts from source code.",
        False,
    ),
    (
        "12. File: data_preprocessing.py",
        "This file cleans and prepares the dataset for training. "
        "Raw data is usually not ready for Machine Learning. "
        "This script handles missing values, removes outliers, converts text categories into numerical format, scales numeric variables, and splits the data into training and testing sets.",
        False,
    ),
    (
        "13. Missing value handling explained",
        "Some generated rows intentionally contain missing values to simulate real-world data. "
        "For numeric columns, the project uses median imputation. "
        "For categorical columns, it uses most-frequent imputation. "
        "If this step is skipped, many machine learning models may fail or produce unreliable results.",
        False,
    ),
    (
        "14. Outlier removal using IQR explained",
        "Outliers are values that are far away from the normal pattern, such as very extreme area or price values. "
        "This project uses the Interquartile Range method to identify and remove such values from the training data. "
        "This helps reduce distortion and often improves regression stability.",
        False,
    ),
    (
        "15. Categorical encoding explained",
        "Machine Learning models usually cannot work directly with text labels like Madhapur, Yes, or Furnished. "
        "This project uses One-Hot Encoding to convert those categories into numerical columns. "
        "That allows the model to use categorical information without pretending those categories have a natural order.",
        False,
    ),
    (
        "16. Feature scaling explained",
        "Different numeric columns can have very different ranges. "
        "Area can be in the thousands, while BHK is only between 1 and 4. "
        "This project uses StandardScaler to normalize numeric values. "
        "That helps some algorithms train more smoothly and fairly.",
        False,
    ),
    (
        "17. Train-test split explained",
        "The dataset is divided into a training set and a testing set. "
        "The model learns from the training set, while the testing set is used later to check how good the model is on unseen data. "
        "This is one of the most important ideas in machine learning because it prevents fake confidence from memorizing the same data.",
        False,
    ),
    (
        "18. File: model_training.py",
        "This file is the training engine of the project. "
        "It loads preprocessed data, creates several candidate models, trains them, evaluates them on the test set, compares their metrics, picks the best one, and saves it. "
        "This file turns the project from a data pipeline into a true learning system.",
        False,
    ),
    (
        "19. Why multiple models are used",
        "A strong ML workflow should compare several models instead of trusting one guess. "
        "Different algorithms behave differently. "
        "Some are simple and interpretable. Some are more powerful. "
        "By training multiple models and comparing them on the same test data, the project chooses the best model more scientifically.",
        False,
    ),
    (
        "20. Linear Regression explained",
        "Linear Regression is the simplest baseline model used here. "
        "It tries to find a direct mathematical relationship between features and price. "
        "It is useful because it is easy to understand, fast to train, and often provides a strong benchmark for comparison.",
        False,
    ),
    (
        "21. Random Forest Regressor explained",
        "Random Forest creates many decision trees and averages their predictions. "
        "This helps reduce overfitting compared to a single tree and captures nonlinear relationships in the data. "
        "It is a strong general-purpose model for structured tabular datasets like house data.",
        False,
    ),
    (
        "22. XGBoost Regressor explained",
        "XGBoost is an advanced boosting model. "
        "Instead of building all trees independently, it builds them in sequence. "
        "Each new tree tries to correct the mistakes of the previous ones. "
        "That is why XGBoost is often powerful for tabular prediction problems.",
        False,
    ),
    (
        "23. Folder: models/",
        "This folder stores the trained artifacts. "
        "house_price_model.pkl is the saved machine learning pipeline that includes preprocessing and the fitted model. "
        "model_metadata.json stores supporting values such as the best model name, range information, default floor value, and list of supported locations.",
        False,
    ),
    (
        "24. Why model saving matters",
        "Training can take time, but prediction should be fast. "
        "By saving the best model after training, the project can load it again later without repeating the training process. "
        "This is exactly what happens when the web app gives a price prediction.",
        False,
    ),
    (
        "25. File: model_evaluation.py",
        "This file evaluates trained models and creates visual analysis outputs. "
        "It calculates regression metrics such as MAE, RMSE, and R2 score. "
        "It also creates plots to show actual vs predicted values, feature importance, and residual distribution.",
        False,
    ),
    (
        "26. MAE explained",
        "MAE means Mean Absolute Error. "
        "It tells the average size of the prediction mistakes in lakhs. "
        "For example, if MAE is 10, then the model is off by around 10 lakhs on average. "
        "Lower MAE is better.",
        False,
    ),
    (
        "27. RMSE explained",
        "RMSE means Root Mean Squared Error. "
        "It is also an error metric, but it gives more penalty to large mistakes. "
        "That makes it useful when you want to strongly punish predictions that are very wrong.",
        False,
    ),
    (
        "28. R2 score explained",
        "R2 score tells how much of the variation in house prices is explained by the model. "
        "The closer it is to 1, the better the fit. "
        "A high R2 does not mean perfection, but it does mean the model is capturing a strong part of the pricing pattern.",
        False,
    ),
    (
        "29. Folder: outputs/",
        "This folder stores generated results such as model_metrics.csv and visual plot files. "
        "It acts like the report folder of the project. "
        "When you want to show evidence of model quality, this is where you look.",
        False,
    ),
    (
        "30. File: predict.py",
        "This file is the reusable prediction module. "
        "It loads the trained model and metadata, builds a single-row input table from user data, runs the model, and returns the predicted price and a confidence note. "
        "This file is useful because both command-line testing and the web app can call the same prediction function.",
        False,
    ),
    (
        "31. Why predict.py is separate from app.py",
        "Keeping prediction logic in a separate file is a clean engineering decision. "
        "If prediction code is mixed directly into the Flask app, reuse becomes harder. "
        "A separate prediction module makes the project easier to test, maintain, and expand later.",
        False,
    ),
    (
        "32. File: app.py",
        "This file is the Flask backend. "
        "It creates the web server, loads metadata, renders the template, and exposes the prediction API. "
        "When the user opens the website, Flask serves the HTML page. "
        "When the user clicks Predict Price, Flask receives the request, calls the prediction module, and returns the response.",
        False,
    ),
    (
        "33. Backend routes in app.py",
        "The slash route shows the main interface page. "
        "The /api/predict route accepts JSON input and returns prediction output. "
        "These routes are the communication path between the browser and the model.",
        False,
    ),
    (
        "34. Folder: templates/",
        "This folder stores HTML templates for Flask. "
        "The main file is index.html. "
        "HTML defines the visible layout of the app, such as the navigation bar, form, result card, and informational sections.",
        False,
    ),
    (
        "35. File: templates/index.html",
        "This file defines the page structure. "
        "It contains the prediction form, the hero area, the results panel, the model insights section, and the city coverage section. "
        "It also includes Jinja template placeholders so Flask can inject locations, metrics, and metadata into the page dynamically.",
        False,
    ),
    (
        "36. Folder: static/",
        "This folder stores the frontend assets needed by the HTML page. "
        "It is divided into CSS and JavaScript folders so styling and behavior remain organized.",
        False,
    ),
    (
        "37. File: static/css/style.css",
        "This file controls the design of the application. "
        "It defines the color palette, fonts, gradients, cards, spacing, transitions, animations, and responsive layout behavior. "
        "A beginner should understand that CSS does not change the logic of the project, but it strongly improves usability and presentation quality.",
        False,
    ),
    (
        "38. File: static/js/app.js",
        "This file controls frontend behavior. "
        "It updates slider labels, toggles buttons and chips, switches visible sections like Predict, Insights, and Coverage, sends data to the Flask API using fetch, receives the response, and updates the result card in the browser. "
        "Without this file, the UI would be mostly static and much less interactive.",
        False,
    ),
    (
        "39. File: requirements.txt",
        "This file lists the Python dependencies needed to run the project. "
        "It allows another machine to recreate the same environment with a single installation command. "
        "This is a very important part of professional project sharing.",
        False,
    ),
    (
        "40. File: Procfile",
        "This file is used during deployment. "
        "Platforms like Railway use it to understand how the application should start. "
        "In this project, the Procfile tells Railway to run the Flask app using Gunicorn.",
        False,
    ),
    (
        "41. File: README.md",
        "The README file is the main project explanation inside the repository. "
        "It helps users and reviewers understand what the project is, how to install it, how to run it, and how the system works. "
        "A strong README makes a project much more accessible.",
        False,
    ),
    (
        "42. File: generate_project_guide_pdf.py",
        "This file creates the PDF guide itself. "
        "It uses the ReportLab library to turn structured text into a formatted PDF document. "
        "That makes it easier to submit or share a long explanation outside the codebase.",
        False,
    ),
    (
        "43. Technology: Python",
        "Python is the main language used in the project. "
        "It is popular because it is readable, flexible, and has a rich ecosystem for data science, machine learning, backend development, automation, and scripting. "
        "In this project, Python is used everywhere from data generation to backend routing.",
        False,
    ),
    (
        "44. Technology: Pandas",
        "Pandas is used for tabular data handling. "
        "You can imagine it like a smart spreadsheet inside Python. "
        "It helps read CSV files, manipulate columns, filter rows, inspect missing values, and prepare data for training and prediction.",
        False,
    ),
    (
        "45. Technology: NumPy",
        "NumPy provides fast numerical operations. "
        "It is used in this project for random number generation, array-based calculations, noise generation, and mathematical operations related to dataset generation and evaluation.",
        False,
    ),
    (
        "46. Technology: Scikit-learn",
        "Scikit-learn is the main machine learning library here. "
        "It provides preprocessing tools, train-test split, pipelines, column transformers, evaluation metrics, and models like Linear Regression and Random Forest. "
        "It is one of the most important libraries in the project.",
        False,
    ),
    (
        "47. Technology: XGBoost",
        "XGBoost is used for advanced gradient boosting. "
        "It is especially useful in tabular prediction tasks because it can learn complex patterns and interactions among features. "
        "It is included to make the model comparison more realistic and professional.",
        False,
    ),
    (
        "48. Technology: Joblib",
        "Joblib is used to save and load trained models. "
        "Without Joblib, the app would need to retrain every time it runs, which would be inefficient. "
        "Saving the model makes prediction fast and reusable.",
        False,
    ),
    (
        "49. Technology: Matplotlib",
        "Matplotlib is the plotting library used to create evaluation visuals. "
        "It helps produce charts such as actual vs predicted scatter plots and other diagnostic figures.",
        False,
    ),
    (
        "50. Technology: Seaborn",
        "Seaborn builds on Matplotlib and helps create cleaner and more attractive statistical plots. "
        "In this project it is useful for charts like feature importance and residual distributions.",
        False,
    ),
    (
        "51. Technology: Flask",
        "Flask is the backend web framework. "
        "It is lightweight and simple, which makes it a good choice for an ML web application where the main goal is to expose model predictions through a browser interface.",
        False,
    ),
    (
        "52. Technology: HTML, CSS, and JavaScript",
        "HTML creates structure, CSS creates visual design, and JavaScript creates interactivity. "
        "Together, they build the frontend of the project. "
        "The user sees HTML and CSS, and the user interactions are handled through JavaScript.",
        False,
    ),
    (
        "53. Technology: Git and GitHub",
        "Git is used for version control, which means tracking project history over time. "
        "GitHub is used to host the repository online. "
        "These tools are important because they support project sharing, collaboration, backup, and deployment workflows.",
        False,
    ),
    (
        "54. Technology: Gunicorn",
        "Gunicorn is a production-ready Python server used when deploying Flask apps. "
        "The local Flask development server is useful for testing, but Gunicorn is more appropriate for hosted environments like Railway.",
        False,
    ),
    (
        "55. Technology: Railway",
        "Railway is the cloud platform selected for deployment. "
        "It can pull code from GitHub, install the dependencies, read the Procfile, and run the project online. "
        "That makes it a practical deployment option for portfolio-ready Python applications.",
        False,
    ),
    (
        "56. End-to-end connection of all files",
        "hyderabad_locations.py defines the city coverage. "
        "generate_dataset.py creates the housing dataset. "
        "data_preprocessing.py cleans and transforms the data. "
        "model_training.py trains and saves the best model. "
        "model_evaluation.py measures how good the model is. "
        "predict.py loads the saved model for new predictions. "
        "app.py exposes that prediction ability through Flask. "
        "index.html, style.css, and app.js turn the prediction system into a real user interface.",
        False,
    ),
    (
        "57. Why this project is good for a teacher or interviewer",
        "This project demonstrates both ML knowledge and software engineering discipline. "
        "It shows data handling, preprocessing, regression modeling, evaluation, model persistence, backend integration, frontend development, documentation, Git usage, and deployment readiness. "
        "That makes it much stronger than a simple code demo.",
        False,
    ),
    (
        "58. Final conclusion",
        "This is a complete Machine Learning application, not just a model file. "
        "It includes data creation, data cleaning, training, evaluation, prediction, interface design, backend logic, deployment preparation, and documentation. "
        "If you understand every file in this project, you understand the full skeleton of a beginner-friendly end-to-end ML product.",
        False,
    ),
]


def add_section(story, styles, title: str, body: str, is_title: bool) -> None:
    """Append a section to the PDF story."""
    if is_title:
        story.append(Paragraph(title, styles["title_custom"]))
        story.append(Spacer(1, 0.18 * inch))
        story.append(Paragraph(body, styles["body_custom"]))
        return

    story.append(Spacer(1, 0.14 * inch))
    story.append(Paragraph(title, styles["heading_custom"]))
    story.append(Spacer(1, 0.06 * inch))
    story.append(Paragraph(body, styles["body_custom"]))


def build_story(styles):
    """Build the PDF content as reportlab flowables."""
    story = []
    for index, (title, body, is_title) in enumerate(SECTIONS):
        add_section(story, styles, title, body, is_title)
        if index == 41:
            # Split the guide before the long technologies section to keep layout readable.
            story.append(PageBreak())
    return story


def main():
    """Generate the detailed PDF guide."""
    output_path = Path("outputs") / "Hyderabad_House_Price_Prediction_Guide.pdf"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="title_custom",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=25,
            textColor=colors.HexColor("#1e1040"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="heading_custom",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#6c35de"),
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="body_custom",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=14.8,
            textColor=colors.HexColor("#222222"),
            spaceAfter=6,
        )
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=38,
        bottomMargin=38,
        title="Hyderabad House Price Prediction Detailed Guide",
        author="Codex",
    )
    doc.build(build_story(styles))
    print(output_path.resolve())


if __name__ == "__main__":
    main()
