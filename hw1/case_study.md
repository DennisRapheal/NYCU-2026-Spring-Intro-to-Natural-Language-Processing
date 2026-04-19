# BERT Case Study

- before_mode: `stage1`
- model_name: `digitalepidemiologylab/covid-twitter-bert-v2`
- stage2_ckpt_path: `../ckpt/BERT/best_model.pth`
- stage1_ckpt_path: `../ckpt/BERT/best_stage1_classifier.pth`

## Example 1 (ID = 1298188564962975746)

**Tweet**: A senior Catholic archbishop has warned he is “deeply troubled” by Australia’s vaccine deal with AstraZeneca, saying the potential vaccine uses a fetal cell line that creates an “ethical quandary” for Christians. https://t.co/wcozpHZodQ

**Ground Truth Labels**: ingredients, religious

**Chosen Analysis Label**: `religious`

**Before Top Labels**: country (0.667), side-effect (0.665), none (0.638), religious (0.630), ingredients (0.521)

**After Top Labels**: religious (1.000), ingredients (0.999), side-effect (0.045), political (0.011), none (0.009)

**Target `religious` prob**: before = 0.6298, after = 1.0000

### Top Attention Tokens

- Before: ##q [pos=59, score=0.0979], . [pos=45, score=0.0381], by [pos=13, score=0.0248], is [pos=8, score=0.0211], ##dar [pos=40, score=0.0153], deeply [pos=10, score=0.0121], troubled [pos=11, score=0.0095], ethical [pos=38, score=0.0090]
- After:  by [pos=13, score=0.0228], is [pos=8, score=0.0213], fetal [pos=31, score=0.0204], s [pos=16, score=0.0195], with [pos=19, score=0.0193], cell [pos=32, score=0.0192], a [pos=30, score=0.0186], line [pos=33, score=0.0180]

### Top Leave-One-Out Important Tokens

- Before: wc [pos=54, score=0.2935], as [pos=20, score=0.2398], ##q [pos=59, score=0.2275], ##tra [pos=21, score=0.1389], https [pos=46, score=0.1055], “ [pos=9, score=0.0113], ” [pos=12, score=0.0105], ” [pos=42, score=0.0037]
- After:  christians [pos=44, score=7.1532], for [pos=43, score=3.5905], ##dar [pos=40, score=1.2796], catholic [pos=3, score=1.2253], ##tra [pos=21, score=0.9647], ##zen [pos=22, score=0.8191], as [pos=20, score=0.7824], quan [pos=39, score=0.7797]

### Short Interpretation

- You can describe whether finetuning shifts the model from generic COVID-related words to label-specific trigger phrases.
- For the report, prioritize the leave-one-out tokens as the main evidence, and use attention tokens as supporting evidence.

## Example 2 (ID = 1339697165879402497)

**Tweet**: @adamfeuerstein Ohhhhh aahhhhhh ohhhhhh anti-science within science? Unbelievable. Because every argument against puppy Moderna or even abstain is automatically anti-science. Moderna is a religion already!!!!!

**Ground Truth Labels**: pharma, religious

**Chosen Analysis Label**: `religious`

**Before Top Labels**: ineffective (0.747), religious (0.731), conspiracy (0.537), country (0.521), political (0.514)

**After Top Labels**: religious (1.000), pharma (0.811), ingredients (0.203), country (0.197), political (0.077)

**Target `religious` prob**: before = 0.7311, after = 1.0000

### Top Attention Tokens

- Before: ! [pos=52, score=0.0784], or [pos=32, score=0.0364], . [pos=24, score=0.0195], ##stein [pos=5, score=0.0178], ##uer [pos=4, score=0.0167], . [pos=41, score=0.0144], ##a [pos=31, score=0.0132], ? [pos=22, score=0.0122]
- After:  or [pos=32, score=0.0176], . [pos=24, score=0.0175], puppy [pos=29, score=0.0175], every [pos=26, score=0.0170], ? [pos=22, score=0.0167], ##h [pos=16, score=0.0166], argument [pos=27, score=0.0163], already [pos=47, score=0.0159]

### Top Leave-One-Out Important Tokens

- Before: science [pos=21, score=0.6702], religion [pos=46, score=0.5736], ##hh [pos=10, score=0.5569], unbelievable [pos=23, score=0.5527], ! [pos=52, score=0.5395], ##stein [pos=5, score=0.5170], ? [pos=22, score=0.5048], ##hh [pos=7, score=0.4799]
- After:  religion [pos=46, score=14.8575], modern [pos=42, score=1.6362], modern [pos=30, score=1.3700], ##tain [pos=35, score=1.2213], abs [pos=34, score=0.8577], ##a [pos=43, score=0.7395], ##a [pos=31, score=0.5812], adam [pos=2, score=0.3805]

### Short Interpretation

- You can describe whether finetuning shifts the model from generic COVID-related words to label-specific trigger phrases.
- For the report, prioritize the leave-one-out tokens as the main evidence, and use attention tokens as supporting evidence.

## Example 3 (ID = 1298130815679975424)

**Tweet**: Religious leaders set to boycott Oxford University vaccine developed using aborted foetus | ABC News https://t.co/cAV1hwAqu5

**Ground Truth Labels**: ingredients, religious

**Chosen Analysis Label**: `religious`

**Before Top Labels**: side-effect (0.762), religious (0.706), country (0.615), ingredients (0.606), rushed (0.591)

**After Top Labels**: religious (1.000), ingredients (0.999), none (0.025), pharma (0.013), side-effect (0.010)

**Target `religious` prob**: before = 0.7058, after = 1.0000

### Top Attention Tokens

- Before: ##5 [pos=31, score=0.0412], ##tus [pos=14, score=0.0299], vaccine [pos=8, score=0.0157], | [pos=15, score=0.0129], / [pos=25, score=0.0128], leaders [pos=2, score=0.0117], to [pos=4, score=0.0114], ##qu [pos=30, score=0.0103]
- After:  ##orted [pos=12, score=0.0491], boycott [pos=5, score=0.0441], ##tus [pos=14, score=0.0353], using [pos=10, score=0.0311], | [pos=15, score=0.0308], vaccine [pos=8, score=0.0302], ab [pos=11, score=0.0292], to [pos=4, score=0.0283]

### Top Leave-One-Out Important Tokens

- Before: ##5 [pos=31, score=0.7413], ##1 [pos=28, score=0.2893], ##v [pos=27, score=0.2557], ca [pos=26, score=0.2269], ab [pos=11, score=0.1017], . [pos=23, score=0.0953], vaccine [pos=8, score=0.0949], ##qu [pos=30, score=0.0593]
- After:  religious [pos=1, score=18.7205], leaders [pos=2, score=1.6519], developed [pos=9, score=0.9900], ca [pos=26, score=0.7526], ##1 [pos=28, score=0.5999], boycott [pos=5, score=0.5822], using [pos=10, score=0.5085], abc [pos=16, score=0.4285]

### Short Interpretation

- You can describe whether finetuning shifts the model from generic COVID-related words to label-specific trigger phrases.
- For the report, prioritize the leave-one-out tokens as the main evidence, and use attention tokens as supporting evidence.
