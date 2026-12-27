"""Explicit whitelist: a manifest cannot import arbitrary Python modules."""
from typing import Protocol


class ModelAdapter(Protocol):
    def load(self, payload): ...
    def inspect(self): ...
    def predict(self, values): ...
    def evaluate(self, values, targets, metric): ...
    def diagnose(self, observed, seed): ...
    def propose_interventions(self): ...
    def train(self, observed, config): ...
    def save(self): ...
    def verify(self, *args, **kwargs): ...


class TabularAdapter:
    def load(self, payload):
        from autonomy.tabular import load_package
        self.model, self.meta = load_package(payload)
        return self

    def inspect(self):
        return {'family':self.model.family,'task':self.model.task,'features':self.meta['features'],
                'parameters':self.model.parameter_count(),'safe_numeric_only':True}

    def predict(self, values):
        return self.model.predict((values-self.meta['mean'])/self.meta['scale'])

    def evaluate(self, values, targets, metric):
        return self.model.evaluate((values-self.meta['mean'])/self.meta['scale'],targets,metric)

    def diagnose(self, observed, seed):
        from reliable.diagnosis import diagnose
        return diagnose(observed,self.model,seed)

    def propose_interventions(self):
        from repair3.engine import ACTION_DEFINITIONS
        return [item[0] for item in ACTION_DEFINITIONS]

    def train(self, observed, config):
        from reliable.search import improve
        return improve(observed,self.model,config)

    def save(self):
        from autonomy.tabular import package_for
        return package_for(self.model,self.meta)

    def verify(self, *args, **kwargs):
        from autonomy.proof import verify
        return verify(*args,**kwargs)


def catalogue():
    return [{'id':'tabular','tasks':['regression','classification'],'families':['linear','mlp'],
             'formats':['taskmint.mlp/1','taskmint.autonomy-model/1'], 'status':'supported',
             'limits':'Numeric CSV; 80–20000 rows; up to128 features; up to16 classes; one hidden layer; numeric checkpoints only'},
            {'id':'vision','tasks':['image_classification'],'status':'bounded_reference_scenario','upload':'Known architecture safetensors only; see domain manifest'},
            {'id':'transformer','tasks':['text_classification'],'status':'bounded_reference_scenario','upload':'Known small pretrained architecture; see domain manifest'}]
