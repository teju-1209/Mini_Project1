
                   Real-Time Anomaly Detection using Jetson Nano

# Project Overview
- This project implements a real-time anomaly detection system using NVIDIA Jetson Nano 
- The `ssd-mobilenet-v2` deep learning model.
- The system identifies forbidden or unusual objects such as food, drinks, jewellery, and bags in restricted environments (e.g., libraries or labs) through live camera feed analysis.
- When an anomaly is detected, the system:
     - Highlights the object with a red bounding box with description
     - Logs the event with a timestamp and detected object details in a CSV file
     - Captures a screenshot of the anomaly frame for review


# Technologies Used
- Python 3
- NVIDIA Jetson Inference Library
- SSD-Mobilenet-v2 - pre-trained object detection model
- Jetson Utils for camera and video rendering
- Pandas & CSV for logging anomalies



# Key Features
-> Real-time object detection from USB camera 
-> Automatically detects anomalies based on predefined rules:
  -  Food/Drink items (e.g., bottles, cups, bananas, apples, sandwiches)
  -  Jewelry (e.g., watches, necklaces, bracelets, rings)
  -  Bags (e.g., backpacks, handbags, suitcases)
  
-> Logs all anomalies with:
  - Timestamp
  - Type of anomaly
  - Detected objects
-> Saves anomaly frames as images (`.jpg`)
-> Exports structured anomaly logs in both:
  - `anomaly_log.csv` (raw log)
  - `anomaly_log_pandas.csv` (DataFrame format)



# How It Works
1. The program continuously reads frames from the USB camera using Jetson utilities.
2. Each frame is processed through the `ssd-mobilenet-v2` detection network.
3. Detected objects are compared against defined anomaly lists:
   - Food/Drink items
   - Jewelry
   - Bags
4. When an anomaly is found:
   - The object is highlighted with a red bounding box.
   - A timestamped entry is written to `anomaly_log.csv`.
   - A copy of the frame is saved as an image in the `anomaly_images/` folder.
5. Periodically, the logged data is saved as a Pandas DataFrame to `anomaly_log_pandas.csv`.


# Repository Structure
📁 Veeramachaneni_Lab4_AnomalyDetection/
│
├── detect_anomaly_final_boxes_red.py # Main Python script
├── anomaly_log.csv # Primary anomaly log (CSV)
├── anomaly_log_pandas.csv # Processed log using Pandas
├── 📁 anomaly_images/ # Saved screenshots of anomaly frames
│ ├── anomaly_2025-10-28_00-15-21.jpg
│ ├── anomaly_2025-10-28_00-16-02.jpg
│ └── ...
└── README.md # Project documentation

*Console Log*
Detected: ['person', 'bottle' , 'food/Drink']
[ALERT] 2025-10-28 00:15:21 -> Food/Drink not allowed: bottle
[INFO] Saved anomaly screenshot: anomaly_2025-10-28_00-15-21.jpg


*anomaly_log.csv*

| timestamp           | anomaly_reason                  | detected_objects           |
|---------------------|----------------------------------|-----------------------------|
| 2025-10-28 00:15:21 | Food/Drink not allowed: bottle   | person, bottle              |
| 2025-10-28 00:18:44 | Bag detected: backpack           | person, backpack            |

---

# Setup and Run Instructions

1. cd AI_PROJECTS/Mini_Project1 - to find files
2. cd jetson-inference/docker/run.sh
3. cd jetson-inference/docker/run.sh/AI_PROJECTS/Mini_Project1
4. command  - python3 detect_anomaly.py

# View Logs and Results

📄 anomaly_log.csv – real-time log of all anomaly detections

📄 anomaly_log_pandas.csv – same data in Pandas format

🖼️ anomaly_images/ – saved anomaly screenshots


 # 👩‍💻 Author

Tejaswini Veeramachaneni
🎓 Data Science Graduate Student
GitHub link  : https://github.com/teju-1209
LinkedIn Lik : https://www.linkedin.com/in/teju1209/
University of Maryland, Baltimore County (UMBC)
📍 Baltimore, Maryland, USA

📜 License

This project was developed as part of academic coursework of Applied AI in the Data Science program at UMBC.
It builds upon open-source Jetson Inference examples provided by NVIDIA.
You may use, modify, and share this project for educational and research purposes only.

