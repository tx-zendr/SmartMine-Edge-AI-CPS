from django.urls import path
from apps.accounts.views import LoginUserView, logout_user_view, RegisterUserView, profile_view

urlpatterns = [
    path('login/', LoginUserView.as_view(), name='login'),
    path('logout/', logout_user_view, name='logout'),
    path('register/', RegisterUserView.as_view(), name='register'),
    path('profile/', profile_view, name='profile'),
]
