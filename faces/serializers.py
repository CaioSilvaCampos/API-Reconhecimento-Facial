import re
from rest_framework import serializers


def _normalize_cpf(value: str) -> str:
    digits = re.sub(r'\D', '', value)
    if len(digits) != 11:
        raise serializers.ValidationError('CPF must have exactly 11 digits.')
    return digits


class FaceRegisterSerializer(serializers.Serializer):
    cpf = serializers.CharField(max_length=18)
    photo = serializers.ImageField()

    def validate_cpf(self, value):
        return _normalize_cpf(value)


class FaceVerifySerializer(serializers.Serializer):
    cpf = serializers.CharField(max_length=18)
    photo = serializers.ImageField()

    def validate_cpf(self, value):
        return _normalize_cpf(value)
