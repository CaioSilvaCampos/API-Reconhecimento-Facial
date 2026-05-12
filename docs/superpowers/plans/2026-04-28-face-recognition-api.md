# Face Recognition API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Django REST API with two endpoints — register a face by CPF and verify if a photo matches a registered CPF — running in Docker with SQLite and OpenCV.

**Architecture:** Django + DRF app with a `faces` app containing isolated OpenCV logic in `services.py`. SQLite stored in a Docker volume. Photos stored on disk in `/app/media/faces/`. Haar Cascade detects faces; normalized histogram comparison measures similarity.

**Tech Stack:** Python 3.11, Django 4.2, Django REST Framework 3.14, opencv-python-headless 4.8, SQLite, Docker Compose

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `Dockerfile` | Create | Python 3.11-slim + system OpenCV deps |
| `docker-compose.yml` | Create | Service, ports, volumes, env vars |
| `requirements.txt` | Create | Python dependencies |
| `core/settings.py` | Create | Django config — DB, media, apps |
| `core/urls.py` | Create | Root URL routing |
| `core/wsgi.py` | Create | WSGI entry point |
| `manage.py` | Create | Django management script |
| `faces/models.py` | Create | `Person(cpf, photo_path, created_at)` |
| `faces/services.py` | Create | `detect_face`, `compute_histogram`, `faces_match` |
| `faces/serializers.py` | Create | Input validation for both endpoints |
| `faces/views.py` | Create | `RegisterView`, `VerifyView` |
| `faces/urls.py` | Create | Endpoint URL patterns |
| `faces/tests/test_services.py` | Create | Unit tests for OpenCV logic |
| `faces/tests/test_views.py` | Create | Integration tests for endpoints |

---

## Task 1: Docker scaffold

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `requirements.txt`
- Create: `.dockerignore`

- [ ] **Step 1: Create requirements.txt**

```text
django>=4.2,<5.0
djangorestframework>=3.14
opencv-python-headless>=4.8
Pillow>=10.0
```

- [ ] **Step 2: Create Dockerfile**

```dockerfile
FROM python:3.11-slim

RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/media/faces /app/db

CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]
```

- [ ] **Step 3: Create docker-compose.yml**

```yaml
version: '3.9'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./media:/app/media
      - ./db:/app/db
    environment:
      - DJANGO_SECRET_KEY=dev-secret-key-change-in-prod
      - DEBUG=True
    restart: unless-stopped
```

- [ ] **Step 4: Create .dockerignore**

```
__pycache__
*.pyc
*.pyo
.env
db/
media/
.git
```

- [ ] **Step 5: Commit**

```bash
git add Dockerfile docker-compose.yml requirements.txt .dockerignore
git commit -m "chore: add Docker scaffold"
```

---

## Task 2: Django project init

**Files:**
- Create: `manage.py`
- Create: `core/__init__.py`
- Create: `core/settings.py`
- Create: `core/urls.py`
- Create: `core/wsgi.py`

- [ ] **Step 1: Create manage.py**

```python
#!/usr/bin/env python
import os
import sys

def main():
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'core.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError("Couldn't import Django.") from exc
    execute_from_command_line(sys.argv)

if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Create core/__init__.py**

```python
```

- [ ] **Step 3: Create core/settings.py**

```python
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', 'dev-secret-key')
DEBUG = os.environ.get('DEBUG', 'True') == 'True'
ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.auth',
    'rest_framework',
    'faces',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.middleware.common.CommonMiddleware',
]

ROOT_URLCONF = 'core.urls'
WSGI_APPLICATION = 'core.wsgi.application'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db' / 'db.sqlite3',
    }
}

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'
LANGUAGE_CODE = 'en-us'
USE_TZ = True

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'
```

- [ ] **Step 4: Create core/urls.py**

```python
from django.urls import path, include

urlpatterns = [
    path('api/v1/faces/', include('faces.urls')),
]
```

- [ ] **Step 5: Create core/wsgi.py**

```python
import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'core.settings')
application = get_wsgi_application()
```

- [ ] **Step 6: Verify Django starts**

```bash
pip install -r requirements.txt
mkdir -p db
python manage.py check
```

Expected output: `System check identified no issues (0 silenced).`

- [ ] **Step 7: Commit**

```bash
git add manage.py core/
git commit -m "chore: init Django project"
```

---

## Task 3: faces app + Person model

**Files:**
- Create: `faces/__init__.py`
- Create: `faces/models.py`
- Create: `faces/apps.py`
- Create: `faces/migrations/0001_initial.py` (via makemigrations)

- [ ] **Step 1: Write failing test for Person model**

Create `faces/tests/__init__.py` (empty) and `faces/tests/test_services.py`:

```python
from django.test import TestCase
from faces.models import Person

class PersonModelTest(TestCase):
    def test_create_person(self):
        p = Person.objects.create(cpf='123.456.789-00', photo_path='/media/faces/test.jpg')
        self.assertEqual(p.cpf, '123.456.789-00')
        self.assertIsNotNone(p.created_at)

    def test_cpf_unique(self):
        Person.objects.create(cpf='111.111.111-11', photo_path='/a.jpg')
        with self.assertRaises(Exception):
            Person.objects.create(cpf='111.111.111-11', photo_path='/b.jpg')
```

- [ ] **Step 2: Run test to verify it fails**

```bash
python manage.py test faces.tests.test_services.PersonModelTest
```

Expected: `ModuleNotFoundError` or `App not found` — faces app not yet created.

- [ ] **Step 3: Create faces/__init__.py**

```python
```

- [ ] **Step 4: Create faces/apps.py**

```python
from django.apps import AppConfig

class FacesConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'faces'
```

- [ ] **Step 5: Create faces/models.py**

```python
from django.db import models

class Person(models.Model):
    cpf = models.CharField(max_length=14, unique=True)
    photo_path = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.cpf
```

- [ ] **Step 6: Create and apply migration**

```bash
python manage.py makemigrations faces
python manage.py migrate
```

Expected: `Creating tables... OK`

- [ ] **Step 7: Run test to verify it passes**

```bash
python manage.py test faces.tests.test_services.PersonModelTest
```

Expected: `OK (2 tests)`

- [ ] **Step 8: Commit**

```bash
git add faces/ 
git commit -m "feat: add Person model with CPF and photo_path"
```

---

## Task 4: services.py — OpenCV face logic

**Files:**
- Create: `faces/services.py`
- Modify: `faces/tests/test_services.py` (add service tests)

- [ ] **Step 1: Write failing tests for services**

Append to `faces/tests/test_services.py`:

```python
import numpy as np
from unittest.mock import patch, MagicMock
from django.test import TestCase
from faces import services

class DetectFaceTest(TestCase):
    def test_invalid_bytes_returns_none(self):
        result = services.detect_face(b'not-an-image')
        self.assertIsNone(result)

class ComputeHistogramTest(TestCase):
    def test_returns_normalized_histogram(self):
        roi = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        hist = services.compute_histogram(roi)
        self.assertEqual(hist.shape, (256, 1))

class FacesMatchTest(TestCase):
    def test_identical_histograms_match(self):
        roi = np.random.randint(100, 150, (100, 100), dtype=np.uint8)
        hist = services.compute_histogram(roi)
        match, confidence = services.faces_match(hist, hist)
        self.assertTrue(match)
        self.assertGreaterEqual(confidence, 0.7)

    def test_opposite_histograms_no_match(self):
        roi1 = np.zeros((100, 100), dtype=np.uint8)
        roi2 = np.full((100, 100), 255, dtype=np.uint8)
        hist1 = services.compute_histogram(roi1)
        hist2 = services.compute_histogram(roi2)
        match, _ = services.faces_match(hist1, hist2)
        self.assertFalse(match)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python manage.py test faces.tests.test_services
```

Expected: `ImportError: cannot import name 'services' from 'faces'`

- [ ] **Step 3: Create faces/services.py**

```python
import cv2
import numpy as np

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def detect_face(image_bytes: bytes) -> np.ndarray | None:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    faces = _face_cascade.detectMultiScale(
        img, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    return img[y:y+h, x:x+w]

def compute_histogram(face_roi: np.ndarray) -> np.ndarray:
    hist = cv2.calcHist([face_roi], [0], None, [256], [0, 256])
    cv2.normalize(hist, hist)
    return hist

def faces_match(
    hist1: np.ndarray, hist2: np.ndarray, threshold: float = 0.7
) -> tuple[bool, float]:
    score = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL))
    return score >= threshold, round(score, 4)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python manage.py test faces.tests.test_services
```

Expected: `OK (5 tests)`

- [ ] **Step 5: Commit**

```bash
git add faces/services.py faces/tests/test_services.py
git commit -m "feat: add OpenCV face detection and histogram comparison"
```

---

## Task 5: serializers.py

**Files:**
- Create: `faces/serializers.py`

- [ ] **Step 1: Create faces/serializers.py**

```python
from rest_framework import serializers

class FaceRegisterSerializer(serializers.Serializer):
    cpf = serializers.CharField(max_length=14)
    photo = serializers.ImageField()

class FaceVerifySerializer(serializers.Serializer):
    cpf = serializers.CharField(max_length=14)
    photo = serializers.ImageField()
```

- [ ] **Step 2: Commit**

```bash
git add faces/serializers.py
git commit -m "feat: add DRF serializers for register and verify"
```

---

## Task 6: Register endpoint

**Files:**
- Create: `faces/views.py`
- Create: `faces/urls.py`
- Modify: `faces/tests/test_views.py` (create file with register tests)

- [ ] **Step 1: Write failing tests for RegisterView**

Create `faces/tests/test_views.py`:

```python
import io
import os
import tempfile
import numpy as np
import cv2
from unittest.mock import patch
from django.test import TestCase
from rest_framework.test import APIClient
from faces.models import Person


def make_fake_image_bytes():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


class RegisterViewTest(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.url = '/api/v1/faces/register/'

    @patch('faces.views.services.detect_face')
    def test_register_success_returns_201(self, mock_detect):
        mock_detect.return_value = np.zeros((50, 50), dtype=np.uint8)
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '123.456.789-00', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.data['cpf'], '123.456.789-00')
        self.assertEqual(response.data['message'], 'registered')

    @patch('faces.views.services.detect_face')
    def test_register_no_face_returns_400(self, mock_detect):
        mock_detect.return_value = None
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '123.456.789-00', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Face not detected', response.data['error'])

    @patch('faces.views.services.detect_face')
    def test_register_duplicate_cpf_returns_409(self, mock_detect):
        mock_detect.return_value = np.zeros((50, 50), dtype=np.uint8)
        Person.objects.create(cpf='123.456.789-00', photo_path='/tmp/x.jpg')
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '123.456.789-00', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 409)
        self.assertIn('CPF already registered', response.data['error'])

    def test_register_missing_fields_returns_400(self):
        response = self.client.post(self.url, {'cpf': '123.456.789-00'}, format='multipart')
        self.assertEqual(response.status_code, 400)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python manage.py test faces.tests.test_views.RegisterViewTest
```

Expected: `ImportError` or `404` — views/urls not yet created.

- [ ] **Step 3: Create faces/views.py**

```python
import os
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import Person
from .serializers import FaceRegisterSerializer, FaceVerifySerializer
from . import services


class RegisterView(APIView):
    def post(self, request):
        serializer = FaceRegisterSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        cpf = serializer.validated_data['cpf']
        photo = serializer.validated_data['photo']

        if Person.objects.filter(cpf=cpf).exists():
            return Response(
                {'error': 'CPF already registered'},
                status=status.HTTP_409_CONFLICT,
            )

        image_bytes = photo.read()
        face_roi = services.detect_face(image_bytes)
        if face_roi is None:
            return Response(
                {'error': 'Face not detected'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        photo_dir = os.path.join(settings.MEDIA_ROOT, 'faces')
        os.makedirs(photo_dir, exist_ok=True)
        photo_path = os.path.join(photo_dir, f'{cpf}.jpg')
        with open(photo_path, 'wb') as f:
            f.write(image_bytes)

        Person.objects.create(cpf=cpf, photo_path=photo_path)
        return Response({'cpf': cpf, 'message': 'registered'}, status=status.HTTP_201_CREATED)


class VerifyView(APIView):
    def post(self, request):
        pass  # implemented in Task 7
```

- [ ] **Step 4: Create faces/urls.py**

```python
from django.urls import path
from .views import RegisterView, VerifyView

urlpatterns = [
    path('register/', RegisterView.as_view(), name='face-register'),
    path('verify/', VerifyView.as_view(), name='face-verify'),
]
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
python manage.py test faces.tests.test_views.RegisterViewTest
```

Expected: `OK (4 tests)`

- [ ] **Step 6: Commit**

```bash
git add faces/views.py faces/urls.py faces/tests/test_views.py
git commit -m "feat: add POST /api/v1/faces/register/ endpoint"
```

---

## Task 7: Verify endpoint

**Files:**
- Modify: `faces/views.py` (implement VerifyView.post)
- Modify: `faces/tests/test_views.py` (add verify tests)

- [ ] **Step 1: Write failing tests for VerifyView**

Append to `faces/tests/test_views.py`:

```python
class VerifyViewTest(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.url = '/api/v1/faces/verify/'

    def test_verify_cpf_not_found_returns_404(self):
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '999.999.999-99', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 404)
        self.assertIn('CPF not found', response.data['error'])

    @patch('faces.views.services.detect_face')
    def test_verify_no_face_in_new_photo_returns_400(self, mock_detect):
        mock_detect.return_value = None
        Person.objects.create(cpf='123.456.789-00', photo_path='/tmp/x.jpg')
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '123.456.789-00', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Face not detected', response.data['error'])

    @patch('faces.views.services.faces_match')
    @patch('faces.views.services.compute_histogram')
    @patch('faces.views.services.detect_face')
    def test_verify_match_returns_200(self, mock_detect, mock_hist, mock_match):
        fake_roi = np.zeros((50, 50), dtype=np.uint8)
        mock_detect.return_value = fake_roi
        mock_hist.return_value = np.ones((256, 1), dtype=np.float32)
        mock_match.return_value = (True, 0.95)

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            f.write(make_fake_image_bytes())
            tmp_path = f.name

        try:
            Person.objects.create(cpf='123.456.789-00', photo_path=tmp_path)
            photo = io.BytesIO(make_fake_image_bytes())
            photo.name = 'face.jpg'
            response = self.client.post(self.url, {'cpf': '123.456.789-00', 'photo': photo}, format='multipart')
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.data['match'])
            self.assertEqual(response.data['confidence'], 0.95)
        finally:
            os.unlink(tmp_path)

    def test_verify_missing_fields_returns_400(self):
        response = self.client.post(self.url, {'cpf': '123.456.789-00'}, format='multipart')
        self.assertEqual(response.status_code, 400)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python manage.py test faces.tests.test_views.VerifyViewTest
```

Expected: `FAIL` — VerifyView.post returns None (pass placeholder).

- [ ] **Step 3: Implement VerifyView.post in faces/views.py**

Replace the `VerifyView` class:

```python
class VerifyView(APIView):
    def post(self, request):
        serializer = FaceVerifySerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        cpf = serializer.validated_data['cpf']
        photo = serializer.validated_data['photo']

        try:
            person = Person.objects.get(cpf=cpf)
        except Person.DoesNotExist:
            return Response(
                {'error': 'CPF not found'},
                status=status.HTTP_404_NOT_FOUND,
            )

        image_bytes = photo.read()
        new_face = services.detect_face(image_bytes)
        if new_face is None:
            return Response(
                {'error': 'Face not detected'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        with open(person.photo_path, 'rb') as f:
            registered_bytes = f.read()
        registered_face = services.detect_face(registered_bytes)

        hist_new = services.compute_histogram(new_face)
        hist_registered = services.compute_histogram(registered_face)
        match, confidence = services.faces_match(hist_new, hist_registered)

        return Response({'match': match, 'confidence': confidence}, status=status.HTTP_200_OK)
```

- [ ] **Step 4: Run all tests**

```bash
python manage.py test faces
```

Expected: `OK (9 tests)`

- [ ] **Step 5: Commit**

```bash
git add faces/views.py faces/tests/test_views.py
git commit -m "feat: add POST /api/v1/faces/verify/ endpoint"
```

---

## Task 8: Docker smoke test

**Files:** None (verification only)

- [ ] **Step 1: Build and start containers**

```bash
docker compose up --build -d
```

Expected: `Container ... Started`

- [ ] **Step 2: Run migrations inside container**

```bash
docker compose exec api python manage.py migrate
```

Expected: `Running migrations... OK`

- [ ] **Step 3: Smoke test register endpoint**

```bash
curl -s -o /dev/null -w "%{http_code}" \
  -F "cpf=123.456.789-00" \
  -F "photo=@/path/to/face.jpg" \
  http://localhost:8000/api/v1/faces/register/
```

Expected: `201` (with real face photo) or `400` (no face detected in test image)

- [ ] **Step 4: Smoke test verify endpoint**

```bash
curl -s \
  -F "cpf=123.456.789-00" \
  -F "photo=@/path/to/face.jpg" \
  http://localhost:8000/api/v1/faces/verify/
```

Expected: `{"match": true/false, "confidence": 0.XX}`

- [ ] **Step 5: Commit**

```bash
git add .
git commit -m "chore: verify Docker smoke test passing"
```
