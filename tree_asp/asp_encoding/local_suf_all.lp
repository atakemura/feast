invalid(I1) :- rule(I1),rule(I2),ruleS(I1,S1),ruleS(I2,S2),S1 > S2,Cn = #count{C1 : C1=C2,con(I1,C1),con(I2,C2)},Cn = S2.
valid(I) :- not invalid(I),rule(I).

1{selected(X):valid(X)}.

#show selected/1.