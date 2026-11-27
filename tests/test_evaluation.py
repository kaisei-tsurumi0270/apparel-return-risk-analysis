import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from evaluate import evaluate
from llm_pipeline import parse_label
from analysis import confusion_table,metrics_from_confusion

class EvaluationTests(unittest.TestCase):
    def test_keyed_join_ignores_row_order(self):
        predicted=pd.DataFrame({'review_id':['a','b'],'category':['Bags','Bags'],'risk_prediction':[1,0]})
        gold=pd.DataFrame({'review_id':['b','a'],'category':['Bags','Bags'],'human_risk':[0,1]})
        result=evaluate(predicted,gold,'risk_prediction','human_risk',[0,1])
        self.assertEqual(result['count'].sum(),2)
        self.assertTrue(result.human_label.eq(result.prediction).all())

    def test_unmatched_gold_rejected(self):
        pred=pd.DataFrame({'review_id':['a'],'category':['Bags'],'risk_prediction':[1]})
        gold=pd.DataFrame({'review_id':['b'],'category':['Bags'],'human_risk':[1]})
        with self.assertRaises(ValueError):evaluate(pred,gold,'risk_prediction','human_risk',[0,1])

    def test_strict_parser_never_turns_failed_output_into_zero(self):
        for value in ['10','I think 1','error','', '0 or 1']:
            with self.assertRaises(ValueError):parse_label(value,{0,1})
        self.assertEqual(parse_label(' 0 ',{0,1}),0)

    def test_missing_predicted_class_precision_is_undefined(self):
        counts=pd.DataFrame({'human_label':[0,1],'prediction':[1,1],'count':[3,97]})
        cm=confusion_table(counts,labels=(0,1));metrics=metrics_from_confusion(cm)
        self.assertTrue(pd.isna(metrics.loc[0,'precision']))
        self.assertEqual(metrics.loc[1,'precision'],.97)

if __name__=='__main__':unittest.main()
