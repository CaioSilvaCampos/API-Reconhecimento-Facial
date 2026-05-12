import numpy as np
from django.db import IntegrityError
from django.test import TestCase
from faces.models import Person
from faces import services


class PersonModelTest(TestCase):
    def test_create_person(self):
        p = Person.objects.create(cpf='12345678900', photo_path='/media/faces/test.jpg')
        self.assertEqual(p.cpf, '12345678900')
        self.assertIsNotNone(p.created_at)

    def test_cpf_unique(self):
        Person.objects.create(cpf='11111111111', photo_path='/a.jpg')
        with self.assertRaises(IntegrityError):
            Person.objects.create(cpf='11111111111', photo_path='/b.jpg')


class GetFaceEmbeddingTest(TestCase):
    def test_invalid_bytes_returns_none(self):
        result = services.get_face_embedding(b'not-an-image')
        self.assertIsNone(result)
