"""Ingredient knowledge base used to GENERATE the training dataset and as a fallback matcher.
code letters: E endocrine S skin A allergy C carcinogenic R reproductive O organ P respiratory Y eye K acne
risk: 0 safe, 1 low, 2 moderate, 3 high"""
CONCERNS = ["endocrine_disruption","skin_irritation","allergic_reaction","carcinogenic_concern",
            "reproductive_toxicity","organ_toxicity","respiratory_irritation","eye_irritation","acne_clogged_pores"]
CODE = dict(zip("ESACROPYK", CONCERNS))
CONCERN_TEXT = {
 "endocrine_disruption":"Hormone (endocrine) disruption - thyroid / reproductive hormone effects",
 "skin_irritation":"Skin irritation / contact dermatitis",
 "allergic_reaction":"Allergic reactions / skin sensitisation",
 "carcinogenic_concern":"Possible cancer risk (classified or suspected carcinogen)",
 "reproductive_toxicity":"Fertility / developmental (pregnancy) toxicity",
 "organ_toxicity":"Organ toxicity (liver, kidney, nervous system) on accumulation",
 "respiratory_irritation":"Respiratory irritation / asthma trigger",
 "eye_irritation":"Eye irritation",
 "acne_clogged_pores":"Clogged pores / acne breakouts"}
RISK_NAMES = ["safe","low","moderate","high"]
KB = [
("methylparaben",["methyl paraben"],2,"EA"),("propylparaben",["propyl paraben"],3,"ER"),
("butylparaben",["butyl paraben"],3,"ER"),("ethylparaben",["ethyl paraben"],2,"E"),
("formaldehyde",["formalin"],3,"CAP"),("dmdm hydantoin",[],3,"ACS"),("quaternium-15",[],3,"AC"),
("imidazolidinyl urea",[],2,"AS"),("diazolidinyl urea",[],3,"AC"),("triclosan",[],3,"EO"),
("oxybenzone",["benzophenone-3"],3,"EA"),("octinoxate",["ethylhexyl methoxycinnamate","octyl methoxycinnamate"],2,"E"),
("homosalate",[],2,"E"),("dibutyl phthalate",["dbp"],3,"ER"),("diethyl phthalate",["dep"],2,"E"),
("sodium lauryl sulfate",["sls","sodium dodecyl sulfate"],2,"SY"),("sodium laureth sulfate",["sles"],2,"SY"),
("fragrance",["parfum","perfume","aroma"],2,"AP"),("methylisothiazolinone",["mit"],3,"AS"),
("methylchloroisothiazolinone",["mci"],3,"AS"),("bha",["butylated hydroxyanisole"],3,"EC"),
("bht",["butylated hydroxytoluene"],2,"EA"),("toluene",[],3,"RO"),("p-phenylenediamine",["ppd"],3,"AC"),
("coal tar",[],3,"CS"),("hydroquinone",[],3,"SC"),("lead acetate",[],3,"RO"),
("mineral oil",["paraffinum liquidum"],1,"K"),("petrolatum",["petroleum jelly"],1,"K"),("dimethicone",[],1,"K"),
("peg-40 hydrogenated castor oil",[],1,"S"),("propylene glycol",[],1,"SA"),
("alcohol denat",["denatured alcohol","sd alcohol 40"],2,"SY"),("retinyl palmitate",[],2,"S"),
("talc",[],2,"PC"),("aluminum chlorohydrate",[],1,"S"),("triethanolamine",["tea"],2,"AS"),
("diethanolamine",["dea"],3,"CO"),("cocamide dea",[],2,"C"),("titanium dioxide",["ci 77891"],1,"P"),
("phenoxyethanol",[],1,"SA"),("coconut oil",["cocos nucifera oil"],1,"K"),("isopropyl myristate",[],1,"K"),
("limonene",[],1,"A"),("linalool",[],1,"A"),("cinnamal",[],2,"A"),("benzyl alcohol",[],1,"A"),
("salicylic acid",[],1,"S"),
("sodium benzoate",[],0,""),("potassium sorbate",[],0,""),("water",["aqua"],0,""),
("glycerin",["glycerine"],0,""),("hyaluronic acid",["sodium hyaluronate"],0,""),("niacinamide",[],0,""),
("tocopherol",["vitamin e"],0,""),("panthenol",["vitamin b5"],0,""),
("aloe barbadensis leaf juice",["aloe vera"],0,""),("squalane",[],0,""),
("shea butter",["butyrospermum parkii butter"],0,""),("ceramide np",[],0,""),("allantoin",[],0,""),
("citric acid",[],0,""),("cetyl alcohol",[],0,""),("stearic acid",[],0,""),("zinc oxide",[],0,""),
("xanthan gum",[],0,""),("carbomer",[],0,""),("disodium edta",[],0,""),("ascorbic acid",["vitamin c"],0,""),
("caprylic/capric triglyceride",[],0,""),("ethylhexylglycerin",[],0,""),("butylene glycol",[],0,""),
("cetearyl alcohol",[],0,""),("sodium hydroxide",[],0,""),("tocopheryl acetate",[],0,""),("lactic acid",[],0,""),
]
