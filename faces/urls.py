from django.urls import path
from .views import RegisterView, VerifyView

urlpatterns = [
    path('register/', RegisterView.as_view(), name='face-register'),
    path('verify/', VerifyView.as_view(), name='face-verify'),
]
