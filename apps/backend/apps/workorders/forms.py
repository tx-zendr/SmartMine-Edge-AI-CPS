from django import forms
from apps.workorders.models import WorkOrder

class WorkOrderForm(forms.ModelForm):
    confidence = forms.FloatField(required=False, initial=0.0, widget=forms.NumberInput(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'step': '0.01'}))
    class Meta:
        model = WorkOrder
        fields = [
            'title', 'asset_id', 'asset_type', 'subsystem', 'priority',
            'status', 'fault_code', 'confidence', 'assigned_to',
            'description', 'action_plan', 'resolution_notes'
        ]
        widgets = {
            'title': forms.TextInput(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'placeholder': 'e.g., Nitrogen Pre-Charge Overhaul for Drill Rig 7'}),
            'asset_id': forms.TextInput(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'placeholder': 'e.g., Drill Rig - Ind 7'}),
            'asset_type': forms.Select(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition'}),
            'subsystem': forms.TextInput(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'placeholder': 'e.g., Hydraulic Percussion Chamber'}),
            'priority': forms.Select(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition'}),
            'status': forms.Select(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition'}),
            'fault_code': forms.TextInput(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'placeholder': 'e.g., ACC_LOSS'}),
            'confidence': forms.NumberInput(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'step': '0.01'}),
            'assigned_to': forms.Select(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition'}),
            'description': forms.Textarea(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'rows': 4, 'placeholder': 'Describe mechanical observations, transducer readings, and diagnostic findings.'}),
            'action_plan': forms.Textarea(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'rows': 3, 'placeholder': 'Proposed maintenance actions and safety lock-out procedures.'}),
            'resolution_notes': forms.Textarea(attrs={'class': 'w-full px-4 py-2.5 bg-slate-950 border border-slate-800 rounded-xl text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500/50 transition', 'rows': 3, 'placeholder': 'Field technician sign-off notes upon completion.'}),
        }


    def clean_confidence(self):
        conf = self.cleaned_data.get('confidence', 0.0)
        if conf is not None:
            if conf < 0.0 or conf > 1.0:
                raise forms.ValidationError("Confidence must be a normalized probability between 0.0 and 1.0.")
        return conf
