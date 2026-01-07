# Airboard – A Gesture-Based Virtual Keyboard 

## Overview

**Airboard** is a Python-based computer vision project that enables touch-free interaction using hand gestures. The system allows users to type, draw, and analyze session data without a physical keyboard or mouse, providing an intuitive and hygienic human–computer interaction experience.

The project is implemented using two core modules: a low-level accurate model and a high-level controller with multiple interaction modes.

---

## Project Modules

### `app.py`

* Implements a **low-level, more accurate gesture detection model**
* Responsible for precise hand tracking and gesture recognition
* Acts as the core processing engine

### `app2.py`

* High-level module that integrates multiple user interaction modes
* Uses outputs from `app.py` to deliver different functionalities

---

## Modes Available

### 🖐 Airboard (Virtual Typing)

* Enables typing using hand gestures in the air
* Maps finger movements to virtual keyboard keys
* Touch-free text input

### ✏ Airdraw (Virtual Drawing)

* Allows users to draw in the air using finger movements
* Useful for sketching, writing, and demonstrations

### 📊 Statistics

* Displays session-related data
* Tracks usage metrics and interaction statistics

### ℹ About

* Provides information about the project
* Explains system purpose and features

---

## Features

* Real-time hand gesture recognition
* Multiple interaction modes in a single application
* Accurate low-level model for better precision
* Touch-free and hygienic interaction
* User-friendly mode selection

---

## Technologies Used

* **Python**
* **OpenCV** – Computer vision processing
* **MediaPipe / Hand Tracking Library** (if applicable)
* **NumPy** – Numerical operations

---

## How to Run the Project

1. Clone the repository
2. Install required dependencies:

   ```bash
   pip install -r requirements.txt
   ```
3. Run the high-level application:

   ```bash
   python app2.py
   ```
4. Use hand gestures in front of the camera to interact

---

## Applications

* Virtual typing systems
* Touch-free interfaces
* Assistive technology
* Smart environments
* Educational demonstrations

---

## Future Enhancements

* Improved gesture accuracy
* Customizable keyboard layouts
* Saving and exporting drawings
* Advanced analytics dashboard
* Cross-platform UI integration

---

## Conclusion

Airboard demonstrates an innovative approach to human–computer interaction by combining computer vision with gesture-based control. The project serves as a strong foundation for advanced touch-free systems and real-world interactive applications.

---

## Author

**Prathmesh Balsurkar**
