"""Interface de bureau (PyQt6) qui simule un GAB : saisie d'une transaction et verdict du modèle.

Une alerte e-mail peut être envoyée en cas de fraude probable ; elle n'est activée que si
les variables d'environnement FRAUD_ALERT_SENDER, FRAUD_ALERT_PASSWORD et
FRAUD_ALERT_RECEIVER sont définies (voir .env.example). Aucun identifiant n'est dans le code.
"""
import os
import smtplib
import sys
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import pandas as pd
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QGridLayout, QFormLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QVBoxLayout, QWidget,
)

from fraud_model import DEFAULT_THRESHOLD, FEATURES, fraud_probability, load_artifacts

model, scaler = load_artifacts()


def send_alert_email(amount: float) -> str:
    sender = os.environ.get("FRAUD_ALERT_SENDER")
    password = os.environ.get("FRAUD_ALERT_PASSWORD")
    receiver = os.environ.get("FRAUD_ALERT_RECEIVER")
    if not (sender and password and receiver):
        return "Alerte e-mail désactivée (identifiants non configurés)."

    msg = MIMEMultipart()
    msg["From"], msg["To"], msg["Subject"] = sender, receiver, "🚨 Fraude probable détectée sur le GAB"
    body = (
        "Une transaction suspecte a été détectée :\n"
        f"- Montant : {amount} MAD\n"
        f"- Heure : {datetime.now():%Y-%m-%d %H:%M:%S}\n"
    )
    msg.attach(MIMEText(body, "plain"))
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.send_message(msg)
        return "Alerte e-mail envoyée."
    except (OSError, smtplib.SMTPException) as exc:
        return f"Échec de l'envoi de l'alerte e-mail : {exc}"


class GABInterface(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GAB - Détection de fraude bancaire")
        self.setGeometry(200, 100, 800, 600)
        self.setStyleSheet("""
            QWidget { background-color: #f0f2f5; font-family: 'Segoe UI'; font-size: 14px; color: #1e1e1e; }
            QLineEdit { padding: 6px; border: 1px solid #ccc; border-radius: 4px; background-color: #ffffff; }
            QPushButton { background-color: #0078D7; color: white; padding: 10px; font-weight: bold; border-radius: 6px; }
            QPushButton:hover { background-color: #005a9e; }
        """)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout()
        title = QLabel("\U0001F4B3 Entrée des données de transaction")
        title.setFont(QFont("Arial", 16, weight=QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        form = QFormLayout()
        self.amount_input = QLineEdit()
        self.time_input = QLineEdit()
        form.addRow("Montant :", self.amount_input)
        form.addRow("Temps (en secondes) :", self.time_input)
        layout.addLayout(form)

        grid = QGridLayout()
        self.v_inputs = []
        for i in range(28):
            field = QLineEdit()
            self.v_inputs.append(field)
            grid.addWidget(QLabel(f"V{i + 1}:"), i // 4, (i % 4) * 2)
            grid.addWidget(field, i // 4, (i % 4) * 2 + 1)
        layout.addLayout(grid)

        self.result_label = QLabel("")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setWordWrap(True)
        self.result_label.setStyleSheet("font-size: 16px; padding: 10px;")
        layout.addWidget(self.result_label)

        button = QPushButton("Vérifier la transaction")
        button.clicked.connect(self.check_transaction)
        layout.addWidget(button, alignment=Qt.AlignmentFlag.AlignCenter)
        self.setLayout(layout)

    def check_transaction(self):
        try:
            values = [float(self.time_input.text())]
            values += [float(f.text()) for f in self.v_inputs]
            values.append(float(self.amount_input.text()))
            row = pd.DataFrame([values], columns=FEATURES)
            probability = float(fraud_probability(row, model, scaler)[0])
        except ValueError as exc:
            QMessageBox.warning(self, "Erreur", f"Entrée invalide : {exc}")
            return

        if probability >= DEFAULT_THRESHOLD:
            info = send_alert_email(float(self.amount_input.text()))
            self.result_label.setText(f"\U0001F6A8 Fraude probable ({probability:.1%})\n{info}")
            self.result_label.setStyleSheet(
                "color: white; background-color: #e74c3c; font-weight: bold; border-radius: 6px; padding: 10px;")
        else:
            self.result_label.setText(f"\U0001F4B3 Transaction normale ({probability:.1%} de risque)")
            self.result_label.setStyleSheet(
                "color: white; background-color: #27ae60; font-weight: bold; border-radius: 6px; padding: 10px;")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = GABInterface()
    window.show()
    sys.exit(app.exec())
