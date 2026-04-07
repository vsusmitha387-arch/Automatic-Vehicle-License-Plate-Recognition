# Automatic License Plate Recognition (ALPR) System

A professional full-stack AI-based web application for detecting and recognizing vehicle license plates from images and webcam video in real-time.

## Features

- **AI-Powered Detection**: Uses YOLOv8 for accurate license plate detection
- **OCR Recognition**: EasyOCR for text extraction from license plates
- **Image Preprocessing**: Advanced preprocessing for handling real-world challenges
- **Professional UI**: Modern, responsive interface with gradient designs
- **User Authentication**: Secure login system with role-based access
- **Real-time Processing**: Fast detection and recognition
- **History Tracking**: View and download detection history
- **CSV Export**: Export results to CSV format
- **Mobile Responsive**: Works on desktop and mobile devices

## Tech Stack

### Backend
- **Python 3.8+**
- **Flask** - Web framework
- **OpenCV** - Image processing
- **YOLOv8 (Ultralytics)** - Object detection
- **EasyOCR** - Text recognition
- **Flask-Login** - Authentication

### Frontend
- **HTML5** - Structure
- **CSS3** - Styling with gradients and animations
- **JavaScript** - Interactive functionality
- **Font Awesome** - Icons

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or download the project**
   ```bash
   cd alpr-system
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Access the application**
   Open your web browser and go to: http://127.0.0.1:5000

## Login Credentials

The application comes with demo accounts:

- **Admin**: Username: `admin`, Password: `admin123`
- **User**: Username: `user`, Password: `user123`

## Project Structure

```
alpr-system/
├── app.py                 # Flask backend with authentication
├── detector.py            # YOLO-based license plate detection
├── ocr.py                 # OCR processing module
├── utils.py               # Preprocessing and utility functions
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── templates/
│   ├── login.html        # Login page
│   └── index.html        # Main dashboard
├── static/
│   ├── style.css         # Modern CSS styling
│   └── script.js         # Frontend JavaScript
├── uploads/              # Uploaded images (auto-created)
└── results.csv           # Detection results (auto-created)
```

## Usage

### Image Upload
1. Login to the system
2. Click "Drop image here or click to upload" or drag and drop an image
3. Preview the uploaded image
4. Click "Detect License Plate" to process
5. View results with bounding box and extracted text

### Features Available
- **Upload Images**: Support for JPG, PNG, JPEG formats (max 16MB)
- **Real-time Detection**: Fast processing with confidence scores
- **History View**: View all previous detections
- **CSV Export**: Download detection history
- **Responsive Design**: Works on all devices

## API Endpoints

- `GET /` - Main dashboard (requires login)
- `GET /login` - Login page
- `POST /login` - Authenticate user
- `GET /logout` - Logout user
- `POST /detect` - Detect license plate from uploaded image
- `GET /results` - Get detection history
- `GET /download_results` - Download CSV results

## Detection Pipeline

1. **Image Upload**: User uploads vehicle image
2. **Preprocessing**: Apply CLAHE, denoising, and enhancement
3. **Vehicle Detection**: YOLOv8 detects vehicles in the image
4. **Plate Localization**: Extract potential license plate regions
5. **Text Recognition**: EasyOCR extracts text from plate regions
6. **Post-processing**: Clean and validate extracted text
7. **Result Display**: Show bounding box and extracted plate number
8. **Storage**: Save results to CSV with timestamp

## Advanced Features

### Image Preprocessing
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Noise reduction using bilateral filtering
- Perspective correction for skewed plates
- Multi-scale processing for different image sizes

### OCR Enhancement
- Multiple preprocessing attempts
- Text cleaning and validation
- Indian license plate format support
- Confidence scoring

### Error Handling
- Duplicate detection prevention
- File validation and size limits
- Graceful error messages
- Network error handling

## Configuration

### Model Settings
- YOLOv8 nano model for fast inference
- Confidence threshold: 0.5
- Target classes: person, car, motorcycle, bus, truck

### OCR Settings
- Languages: English
- GPU support: Disabled (configurable)
- Multiple preprocessing methods

### File Limits
- Maximum file size: 16MB
- Supported formats: JPG, JPEG, PNG, GIF
- Upload directory: `uploads/`

## Troubleshooting

### Common Issues

1. **Model Download Issues**
   - The first run will download YOLOv8 model (requires internet)
   - Ensure stable internet connection for initial setup

2. **OCR Not Working**
   - EasyOCR models are downloaded on first use
   - Check internet connection for initial OCR setup

3. **Memory Issues**
   - Reduce image size if processing large images
   - Close other applications to free memory

4. **Port Already in Use**
   - Change port in `app.py`: `app.run(port=5001)`

### Performance Tips

- Use images with good lighting for better results
- Ensure license plates are clearly visible
- Avoid extremely blurry or low-resolution images
- For batch processing, consider implementing queue system

## Future Enhancements

- [ ] Real-time webcam detection
- [ ] Video file processing
- [ ] Multiple plate detection in single image
- [ ] Advanced plate format validation
- [ ] Database integration for large-scale deployments
- [ ] REST API for external integrations
- [ ] Docker containerization
- [ ] Cloud deployment support

## License

This project is for educational and demonstration purposes. Please ensure compliance with local regulations regarding license plate recognition systems.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## Support

For issues and questions:
- Check the troubleshooting section
- Review the code comments
- Test with different image types
- Verify all dependencies are installed correctly

---

**Note**: This system is designed for educational and demonstration purposes. Ensure compliance with local privacy laws and regulations when deploying in production environments.
