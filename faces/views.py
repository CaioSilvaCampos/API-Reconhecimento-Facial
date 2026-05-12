import os
import numpy as np
from django.conf import settings
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .models import Person
from .serializers import FaceRegisterSerializer, FaceVerifySerializer
from . import services


def _embedding_path(cpf: str) -> str:
    return os.path.join(settings.MEDIA_ROOT, 'faces', f'{cpf}.npy')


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
        embedding = services.get_face_embedding(image_bytes)
        if embedding is None:
            return Response(
                {'error': 'Face not detected'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        faces_dir = os.path.join(settings.MEDIA_ROOT, 'faces')
        os.makedirs(faces_dir, exist_ok=True)

        photo_path = os.path.join(faces_dir, f'{cpf}.jpg')
        with open(photo_path, 'wb') as f:
            f.write(image_bytes)
        np.save(_embedding_path(cpf), embedding)

        Person.objects.create(cpf=cpf, photo_path=photo_path)
        return Response({'cpf': cpf, 'message': 'registered'}, status=status.HTTP_201_CREATED)


class VerifyView(APIView):
    def post(self, request):
        serializer = FaceVerifySerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        cpf = serializer.validated_data['cpf']
        photo = serializer.validated_data['photo']

        try:
            Person.objects.get(cpf=cpf)
        except Person.DoesNotExist:
            return Response(
                {'error': 'CPF not found'},
                status=status.HTTP_404_NOT_FOUND,
            )

        image_bytes = photo.read()
        new_embedding = services.get_face_embedding(image_bytes)
        if new_embedding is None:
            return Response(
                {'error': 'Face not detected'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            registered_embedding = np.load(_embedding_path(cpf))
        except FileNotFoundError:
            return Response(
                {'error': 'Registered embedding not found'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        match, confidence = services.faces_match(new_embedding, registered_embedding)
        return Response({'match': match, 'confidence': confidence}, status=status.HTTP_200_OK)
