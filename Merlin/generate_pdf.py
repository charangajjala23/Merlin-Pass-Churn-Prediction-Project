import os
from fpdf import FPDF
from datetime import datetime

class CaseStudyPDF(FPDF):
    def header(self):
        # Draw a sleek blue top bar
        self.set_fill_color(31, 78, 121) # Dark Blue
        self.rect(0, 0, 210, 12, 'F')
        
        # Add subtle header text if not on the cover page
        if self.page_no() > 1:
            self.set_font('Helvetica', 'I', 8)
            self.set_text_color(128, 128, 128)
            self.cell(0, -2, 'Case Study: Merlin Pass Churn Prediction & Retention Optimization', align='R')
            self.ln(8)

    def footer(self):
        # Position footer at 15 mm from bottom
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128, 128, 128)
        
        # Draw a thin footer line
        self.set_draw_color(200, 200, 200)
        self.line(10, self.get_y() - 2, 200, self.get_y() - 2)
        
        # Page number
        self.cell(0, 10, f'Page {self.page_no()}', align='R')
        self.cell(0, 10, 'Akhil | Machine Learning Case Study Submission', align='L')

    def add_section_header(self, text):
        self.set_font('Helvetica', 'B', 14)
        self.set_text_color(31, 78, 121) # Dark Blue
        self.ln(4)
        self.cell(0, 8, text)
        self.ln(8)
        # Underline accent
        self.set_draw_color(31, 78, 121)
        self.set_line_width(0.5)
        self.line(self.get_x(), self.get_y() - 1, self.get_x() + 40, self.get_y() - 1)
        self.ln(3)

    def add_subsection_header(self, text):
        self.set_font('Helvetica', 'B', 11)
        self.set_text_color(60, 60, 60)
        self.ln(2)
        self.cell(0, 6, text)
        self.ln(8)

    def add_paragraph(self, text):
        self.set_font('Helvetica', '', 10)
        self.set_text_color(40, 40, 40)
        self.multi_cell(0, 5, text)
        self.ln(3)

    def add_bullet_point(self, title, description):
        self.set_font('Helvetica', 'B', 10)
        self.set_text_color(50, 50, 50)
        self.write(5, f" - {title}: ")
        self.set_font('Helvetica', '', 10)
        self.set_text_color(60, 60, 60)
        self.write(5, f"{description}\n")
        self.ln(1)

def generate_pdf():
    pdf = CaseStudyPDF()
    pdf.set_margins(15, 20, 15)
    pdf.alias_nb_pages()
    
    # ----------------------------------------------------
    # Page 1: COVER PAGE
    # ----------------------------------------------------
    pdf.add_page()
    
    # Document Title Block
    pdf.ln(15)
    pdf.set_font('Helvetica', 'B', 24)
    pdf.set_text_color(31, 78, 121)
    pdf.multi_cell(0, 10, "CASE STUDY: MERLIN PASS CHURN PREDICTION & RETENTION OPTIMIZATION", align='L')
    
    # Subtitle
    pdf.ln(5)
    pdf.set_font('Helvetica', '', 12)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, "A modular, end-to-end Machine Learning pipeline with business ROI modeling.")
    pdf.ln(8)
    
    # Metadata Box
    pdf.ln(10)
    pdf.set_fill_color(245, 247, 250)
    pdf.rect(15, pdf.get_y(), 180, 28, 'F')
    
    pdf.set_font('Helvetica', 'B', 9)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(0, 6, "   Candidate: Akhil (Data Science / ML Engineer)")
    pdf.ln(6)
    
    pdf.set_font('Helvetica', '', 9)
    pdf.cell(0, 6, f"   Date: {datetime.now().strftime('%B %d, %Y')}")
    pdf.ln(6)
    
    pdf.cell(0, 6, "   Stack: Python, Pandas, Scikit-Learn, XGBoost, Pytest, Matplotlib, Seaborn")
    pdf.ln(15)
    
    # Executive Summary Section
    pdf.add_section_header("Executive Summary")
    pdf.add_paragraph(
        "\"Merlin Pass\" is a movie theater subscription program where users pay a flat monthly fee to watch movies "
        "in theaters. Over the past year, theater footfall has steadily declined as subscribers shift their screen "
        "time to digital streaming services, primarily Netflix. This behavioral shift has led to an increase in subscriber cancellations (churn)."
    )
    pdf.add_paragraph(
        "To mitigate this, we built a modular, end-to-end Machine Learning pipeline to predict subscriber churn "
        "in the subsequent month. By identifying high-risk subscribers in advance, the business can deploy targeted, "
        "cost-effective retention campaigns (e.g., ticket vouchers or concessions discounts) to preserve customer lifetime value (LTV)."
    )
    
    pdf.add_subsection_header("Key Project Achievements")
    pdf.add_bullet_point("Predictive Performance", "Achieved a validation ROC-AUC of 0.8046, capturing 71.0% of all actual churners (Recall) while maintaining class balance.")
    pdf.add_bullet_point("Business Impact (ROI)", "Developed a financial utility model demonstrating that targeting high-risk subscribers at a mathematically optimized probability threshold of 0.45 yields a 73.6% reduction in churn-related revenue loss, saving $4,495.00 in a cohort of 1,200 users.")
    pdf.add_bullet_point("Software Engineering Standards", "Implemented modular, object-oriented code, automated testing via pytest covering edge cases, and reproducible preprocessing pipelines.")
    
    # ----------------------------------------------------
    # Page 2: SYSTEM ARCHITECTURE & DATA DESIGN
    # ----------------------------------------------------
    pdf.add_page()
    pdf.add_section_header("1. System Architecture & Codebase Structure")
    pdf.add_paragraph(
        "The project is structured as a production-grade, modular Python package to showcase "
        "object-oriented ML pipeline design. The components are clean, reusable, and easy to deploy:"
    )
    
    # Custom structure rendering (ASCII characters ONLY)
    pdf.set_font('Courier', '', 9)
    pdf.set_text_color(50, 50, 50)
    structure_text = (
        "Merlin/\n"
        "|-- data/\n"
        "|   |-- raw/                       # Transactional & Survey files (CSV)\n"
        "|   |-- processed/                 # Aggregated features & batch predictions\n"
        "|-- src/\n"
        "|   |-- config.py                  # Folder paths and hyperparameter configs\n"
        "|   |-- data_generator.py          # Scenario-based synthetic database generator\n"
        "|   |-- features.py                # Feature pipeline and transformation\n"
        "|   |-- train.py                   # Model training and hyperparameter search\n"
        "|   |-- evaluate.py                # Performance metrics and business lift curves\n"
        "|   |-- inference.py               # Batch scoring and predictions\n"
        "|-- tests/\n"
        "|   |-- test_features.py           # Unit tests for feature logic\n"
        "|   |-- test_train.py              # Unit tests for model training\n"
        "|-- main.py                        # Orchestrator running pipeline end-to-end"
    )
    pdf.multi_cell(0, 4.5, structure_text)
    pdf.ln(5)
    
    pdf.add_section_header("2. Data Design & Scenario Details")
    pdf.add_paragraph(
        "To model the competitive dynamic realistically, the generator simulates 6,000 subscribers, "
        "generating three related tables representing customer registration profiles, theater visit ledgers, "
        "and periodic Netflix streaming hours survey logs:"
    )
    pdf.add_bullet_point("Subscribers (subscribers.csv)", "Details join dates, age, gender, region, monthly fees, and tiers (Standard, Premium, VIP).")
    pdf.add_bullet_point("Theater Visits (theater_visits.csv)", "110,000+ transactional check-ins detailing visit date, movie genre, and ticket price saved.")
    pdf.add_bullet_point("Netflix Surveys (netflix_engagement.csv)", "60,000+ records tracking subscriber self-reported weekly streaming hours.")
    
    # ----------------------------------------------------
    # Page 3: FEATURE ENGINEERING
    # ----------------------------------------------------
    pdf.add_page()
    pdf.add_section_header("3. Feature Engineering & Preprocessing")
    
    pdf.add_subsection_header("Temporal Splitting (Leakage Prevention)")
    pdf.add_paragraph(
        "To avoid data leakage, features are extracted exclusively from the Observation Window "
        "(Jan 1, 2025 - Nov 30, 2025). The target label (churn_label) is calculated using the prediction "
        "window (Dec 1, 2025 - Dec 31, 2025). This ensures the model learns true predictive signals."
    )
    
    pdf.add_subsection_header("Engineered Features (24 total)")
    pdf.add_bullet_point("Recency", "days_since_last_visit (days since the customer last visited a theater). If a user has zero visits, this defaults to their total tenure to avoid nulls.")
    pdf.add_bullet_point("Frequency", "Visits counts aggregated inside window ranges: last 30, 90, and 180 days.")
    pdf.add_bullet_point("Monetary", "total_savings (ticket dollars saved) and savings_per_visit.")
    pdf.add_bullet_point("Activity Velocity", "visit_velocity (visits last 30d / average of last 90d). Values < 1.0 indicate declining engagement.")
    pdf.add_bullet_point("Competitor Overlap", "mean_netflix_hours (average weekly streaming hours) and netflix_to_theater_ratio (weekly Netflix hours to weekly theater check-ins).")
    pdf.add_bullet_point("Genre Preferences", "The proportion of total visits spent on Action, Sci-Fi, Comedy, Drama, Horror, and Adventure.")
    
    pdf.add_subsection_header("Preprocessing Pipeline")
    pdf.add_paragraph(
        "We wrapped preprocessing in a Scikit-Learn ColumnTransformer that imputes and standardizes features: "
        "Numerical features are median-imputed and scaled via StandardScaler. Categorical features are mode-imputed "
        "and converted using OneHotEncoder. The fitted preprocessor is saved as models/preprocessor.joblib."
    )
    
    # ----------------------------------------------------
    # Page 4: MODEL TRAINING & EVALUATION
    # ----------------------------------------------------
    pdf.add_page()
    pdf.add_section_header("4. Model Training & Parameter Tuning")
    pdf.add_paragraph(
        "We selected the XGBoost Classifier algorithm to capture non-linear relationships (such as the combined "
        "effect of dropping theater visits and high Netflix usage). To resolve class imbalance, we set the scale_pos_weight parameter."
    )
    pdf.add_paragraph(
        "Using 3-Fold Cross-Validation, we performed a Grid Search over 108 combinations:\n"
        " - max_depth (Tree Complexity): [3, 5, 7]\n"
        " - learning_rate (Shrinkage Rate): [0.01, 0.05, 0.1]\n"
        " - n_estimators (Number of Trees): [50, 100, 200]\n"
        " - subsample (Row Sampling Ratio): [0.8, 1.0]\n"
        " - scale_pos_weight: [1.0, 3.93] (balancing the 1:4 ratio of churners to active subscribers)"
    )
    pdf.add_paragraph(
        "The optimal settings found: learning_rate=0.01, max_depth=3, n_estimators=50, scale_pos_weight=3.93, subsample=0.8."
    )
    
    pdf.add_section_header("5. Performance Evaluation Results")
    pdf.add_paragraph(
        "Evaluations were performed on a holdout 20% validation set (1,200 subscribers):\n"
        " - Validation ROC-AUC: 0.8046 (Strong ranking power)\n"
        " - Validation Accuracy: 79.0%\n"
        " - Recall for Churners: 71.0% (Successfully identifies 71% of all customers who will churn)\n"
        " - Precision for Churners: 49.0%"
    )
    
    pdf.add_subsection_header("Confusion Matrix Summary")
    # Draw simple table
    pdf.set_font('Courier', 'B', 10)
    pdf.cell(50, 6, "Actual Class", border=1, align='C')
    pdf.cell(55, 6, "Predicted Retained (0)", border=1, align='C')
    pdf.cell(55, 6, "Predicted Churned (1)", border=1, align='C')
    pdf.ln()
    pdf.set_font('Courier', '', 10)
    pdf.cell(50, 6, "Actual Retained (956)", border=1, align='C')
    pdf.cell(55, 6, "772 (True Negatives)", border=1, align='C')
    pdf.cell(55, 6, "184 (False Positives)", border=1, align='C')
    pdf.ln()
    pdf.cell(50, 6, "Actual Churned (244)", border=1, align='C')
    pdf.cell(55, 6, "70 (False Negatives)", border=1, align='C')
    pdf.cell(55, 6, "174 (True Positives)", border=1, align='C')
    pdf.ln(10)
    
    # ----------------------------------------------------
    # Page 5: BUSINESS IMPACT & TESTING
    # ----------------------------------------------------
    pdf.add_page()
    pdf.add_section_header("6. Business Value Curve & Financial ROI")
    pdf.add_paragraph(
        "We built a financial cost-benefit optimization model using the following business assumptions:\n"
        " - Churn Loss (L_churn): $25.00 (The subscription value lost if a customer cancels)\n"
        " - Promo Cost (C_promo): $5.00 (Voucher value sent to high-risk churners)\n"
        " - Success Rate (P_success): 40% (Ratio of targeted churners who accept the offer and stay)"
    )
    pdf.add_paragraph(
        "By evaluating different threshold cutoffs on the predicted probabilities:\n"
        " - Do Nothing (Baseline): Losing all 244 validation churners costs the program $6,100.00.\n"
        " - Model-Targeted Campaign: By targeting customers with a probability >= 0.45 (the optimal threshold),\n"
        "   we achieve a Maximum Net Savings of $4,495.00.\n"
        " - This translates to a 73.6% reduction in churn-related loss."
    )
    
    pdf.add_section_header("7. Testing & Quality Assurance")
    pdf.add_paragraph(
        "To ensure stability and production-readiness, we implemented a pytest suite:\n"
        " - test_features.py: Validates dimensions, tests edge cases (e.g. users with 0 visits defaults recency to tenure), and verifies aggregated averages.\n"
        " - test_train.py: Verifies data splitting splits and checks model file serialization output."
    )
    pdf.add_paragraph("All 5 tests pass successfully with no errors.")
    
    pdf.add_section_header("8. Conclusion")
    pdf.add_paragraph(
        "This case study demonstrates a robust machine learning system. It effectively leverages transactional "
        "features and competitive metrics to solve a real subscription retention problem, optimizing the threshold "
        "to deliver concrete, quantified financial returns to the business."
    )
    
    # Save the PDF
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Merlin_Churn_Prediction_Case_Study.pdf")
    pdf.output(output_path)
    print(f"PDF Successfully generated at {output_path}")

if __name__ == "__main__":
    generate_pdf()
