import io
import os
import numpy as np
import cv2
from unittest.mock import patch
from django.test import TestCase
from rest_framework.test import APIClient
from faces.models import Person

FAKE_EMBEDDING = np.zeros((1, 128), dtype=np.float32)


def make_fake_image_bytes():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()


class RegisterViewTest(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.url = '/api/v1/faces/register/'

    @patch('faces.views.np.save')
    @patch('faces.views.services.get_face_embedding')
    def test_register_success_returns_201(self, mock_embedding, mock_save):
        mock_embedding.return_value = FAKE_EMBEDDING
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '12345678900', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.data['cpf'], '12345678900')
        self.assertEqual(response.data['message'], 'registered')

    @patch('faces.views.services.get_face_embedding')
    def test_register_no_face_returns_400(self, mock_embedding):
        mock_embedding.return_value = None
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '12345678900', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Face not detected', response.data['error'])

    @patch('faces.views.np.save')
    @patch('faces.views.services.get_face_embedding')
    def test_register_duplicate_cpf_returns_409(self, mock_embedding, mock_save):
        mock_embedding.return_value = FAKE_EMBEDDING
        Person.objects.create(cpf='12345678900', photo_path='/tmp/x.jpg')
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '12345678900', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 409)
        self.assertIn('CPF already registered', response.data['error'])

    def test_register_missing_fields_returns_400(self):
        response = self.client.post(self.url, {'cpf': '12345678900'}, format='multipart')
        self.assertEqual(response.status_code, 400)


class VerifyViewTest(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.url = '/api/v1/faces/verify/'

    def test_verify_cpf_not_found_returns_404(self):
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '99999999999', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 404)
        self.assertIn('CPF not found', response.data['error'])

    @patch('faces.views.services.get_face_embedding')
    def test_verify_no_face_in_new_photo_returns_400(self, mock_embedding):
        mock_embedding.return_value = None
        Person.objects.create(cpf='12345678900', photo_path='/tmp/x.jpg')
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '12345678900', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 400)
        self.assertIn('Face not detected', response.data['error'])

    @patch('faces.views.services.faces_match')
    @patch('faces.views.np.load')
    @patch('faces.views.services.get_face_embedding')
    def test_verify_match_returns_200(self, mock_embedding, mock_load, mock_match):
        mock_embedding.return_value = FAKE_EMBEDDING
        mock_load.return_value = FAKE_EMBEDDING
        mock_match.return_value = (True, 0.95)

        Person.objects.create(cpf='12345678900', photo_path='/tmp/x.jpg')
        photo = io.BytesIO(make_fake_image_bytes())
        photo.name = 'face.jpg'
        response = self.client.post(self.url, {'cpf': '12345678900', 'photo': photo}, format='multipart')
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.data['match'])
        self.assertEqual(response.data['confidence'], 0.95)

    def test_verify_missing_fields_returns_400(self):
        response = self.client.post(self.url, {'cpf': '12345678900'}, format='multipart')
        self.assertEqual(response.status_code, 400)
