from django.db import models
from django.contrib.auth.models import User
from django.db.models.signals import post_save
from django.dispatch import receiver

class UserProfile(models.Model):
    ROLES = [
        ('CHIEF_ENGINEER', 'Chief Mine Engineer'),
        ('MAINTENANCE_TECH', 'Edge Maintenance Technician'),
        ('DISPATCH_OPERATOR', 'Fleet Dispatch Operator'),
        ('RESEARCH_AUDITOR', 'Research & CPS Auditor'),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name='profile')
    role = models.CharField(max_length=30, choices=ROLES, default='MAINTENANCE_TECH')
    badge_number = models.CharField(max_length=30, blank=True, default='')
    mine_site = models.CharField(max_length=100, default='TEXMiN Jharia Open-Cast Sector 4')
    department = models.CharField(max_length=100, default='Mechanical & AI-CPS Maintenance')
    phone = models.CharField(max_length=20, blank=True, default='')

    def __str__(self):
        return f"{self.user.username} - {self.get_role_display()}"

@receiver(post_save, sender=User)
def create_or_save_user_profile(sender, instance, created, **kwargs):
    if created:
        UserProfile.objects.create(user=instance)
    else:
        if hasattr(instance, 'profile'):
            instance.profile.save()
