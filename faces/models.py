from django.db import models


class Person(models.Model):
    cpf = models.CharField(max_length=14, unique=True)
    photo_path = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.cpf
