from django.shortcuts import render, redirect
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.views import View
from django.contrib import messages
from apps.accounts.forms import UserRegistrationForm, UserProfileForm
from apps.accounts.models import UserProfile

class LoginUserView(View):
    template_name = 'accounts/login.html'

    def get(self, request):
        if request.user.is_authenticated:
            return redirect('dashboard')
        form = AuthenticationForm()
        return render(request, self.template_name, {'form': form})

    def post(self, request):
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            user = form.get_user()
            login(request, user)
            messages.success(request, f"Welcome back, {user.first_name or user.username}!")
            next_url = request.GET.get('next', 'dashboard')
            return redirect(next_url)
        else:
            messages.error(request, "Invalid username or password.")
            return render(request, self.template_name, {'form': form})


def logout_user_view(request):
    logout(request)
    messages.info(request, "You have been logged out of the SmartMine CPS system.")
    return redirect('home')


class RegisterUserView(View):
    template_name = 'accounts/register.html'

    def get(self, request):
        if request.user.is_authenticated:
            return redirect('dashboard')
        form = UserRegistrationForm()
        return render(request, self.template_name, {'form': form})

    def post(self, request):
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save(commit=False)
            user.set_password(form.cleaned_data['password'])
            user.save()

            # Profile is auto-created by signal, update extra fields
            profile, _ = UserProfile.objects.get_or_create(user=user)
            profile.role = form.cleaned_data.get('role', 'MAINTENANCE_TECH')
            profile.badge_number = form.cleaned_data.get('badge_number', '')
            profile.mine_site = form.cleaned_data.get('mine_site', '')
            profile.save()

            login(request, user)
            messages.success(request, f"Account created successfully for {user.username}. Role: {profile.get_role_display()}")
            return redirect('dashboard')
        else:
            return render(request, self.template_name, {'form': form})


@login_required
def profile_view(request):
    user = request.user
    profile, _ = UserProfile.objects.get_or_create(user=user)

    if request.method == 'POST':
        form = UserProfileForm(request.POST, instance=profile)
        if form.is_valid():
            form.save()
            messages.success(request, "Profile updated successfully.")
            return redirect('profile')
    else:
        form = UserProfileForm(instance=profile)

    return render(request, 'accounts/profile.html', {'form': form, 'profile': profile})
