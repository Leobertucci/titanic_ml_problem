-- exploração básica
SELECT PassengerId, Pclass, Age, SibSp, Parch, Fare, Cabin, Embarked, Sex, Survived
FROM train

SELECT Survived, count(*) from train group by survived

-- sex e classe - muito importantes
select Sex, survived, count(*) from train
group by Sex, survived
-- 314 female, 81 dead, 233 survived -- 577 male, 468 dead, 109 survived

select Pclass , survived, count(*) from train
group by Pclass, survived
-- 206 classe_1, 80d/136s -- 184 classe_2, 97d/87s -- 491 classe_3, 372d/119s

select Sex, Pclass , survived, count(*) from train
group by Sex, Pclass, survived

-- sibsp - quase irrelevante, mulheres com valor alto (3+) morreram um pouco mais
select SibSp, survived, count(*) from train
group by SibSp, survived

select Sex, SibSp, survived, count(*) from train
group by Sex, SibSp, survived

-- Parch - quase irrelevante, mesma coisa do sibsp
select Sex, Parch, survived, count(*) from train
group by Sex, Parch, survived

-- Embarked - redundancia da classe...
select Embarked, Pclass, survived, count(*) from train
group by Embarked, Pclass, survived

-- age - leve relevancia.. de 0 a 17 homens sobrevivem um pouco mais do que o resto das idades
select '0 a 17' as faixa, survived, count(*) from train where age BETWEEN 0 and 17 group by 1, 2 union all
select '18 a 39' as faixa, survived, count(*) from train where age BETWEEN 18 and 39 group by 1, 2 union all
select '40 a 59' as faixa, survived, count(*) from train where age BETWEEN 40 and 59 group by 1, 2  union all
select '60 +' as faixa, survived, count(*) from train where age>=60 group by 1, 2

select Sex, '0 a 17' as faixa, survived, count(*) from train where age BETWEEN 0 and 17 group by 1, 2, 3 union all
select Sex, '18 a 39' as faixa, survived, count(*) from train where age BETWEEN 18 and 39 group by 1, 2, 3 union all
select Sex, '40 a 59' as faixa, survived, count(*) from train where age BETWEEN 40 and 59 group by 1, 2, 3  union all
select Sex, '60 +' as faixa, survived, count(*) from train where age>=60 group by 1, 2, 3

-- fare - enriquece a classe. Os de primeira classe que pagaram mais barato morreram mais
select Pclass , '0 a 29' as fare, survived, count(*) from train where fare BETWEEN 0 and 29 group by 1, 2, 3 union all
select Pclass , '30 a 59' as fare, survived, count(*) from train where fare BETWEEN 30 and 59 group by 1, 2, 3 union all
select Pclass , '60+' as fare, survived, count(*) from train where fare>=60 group by 1, 2, 3

-- cabin - boa descoberta, parece info relevante... As cabines com letra sobreviveram mais mesmo dentre as classes mais baixas
SELECT COALESCE(SUBSTRING(Cabin, 1, 1), '') as letra, survived, count(*) from train
group by letra, survived

SELECT Sex, COALESCE(SUBSTRING(Cabin, 1, 1), '') as letra, survived, count(*) from train
group by Sex, letra, survived

SELECT Pclass, COALESCE(SUBSTRING(Cabin, 1, 1), '') as letra, survived, count(*) from train
group by Pclass, letra, survived

-- abrindo casos especificos
-- mulheres que nao sobreviveram - maioria classe 3
select PassengerId, Pclass, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked, Sex, Survived
from train
where Sex = 'female' and Survived = 1



