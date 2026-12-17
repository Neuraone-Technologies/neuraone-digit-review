-- How much work would manual review require, and which errors would it catch?
SELECT CASE WHEN score < :cutoff THEN 'Review' ELSE 'Automatic' END AS route,
       COUNT(*) AS items, SUM(predicted <> actual) AS errors,
       ROUND(100.0 * AVG(predicted <> actual), 2) AS error_percent
FROM predictions
GROUP BY route ORDER BY route;

-- Which digits have the highest error rates? Keep the denominators.
WITH counts AS (
 SELECT actual, COUNT(*) AS items, SUM(predicted <> actual) AS errors
 FROM predictions GROUP BY actual
)
SELECT actual, items, errors, ROUND(100.0 * errors / items, 2) AS error_percent,
       DENSE_RANK() OVER (ORDER BY 1.0 * errors / items DESC) AS error_rank
FROM counts ORDER BY error_rank, actual;

-- Which incorrect substitutions are most frequent?
SELECT actual, predicted, COUNT(*) AS occurrences
FROM predictions WHERE actual <> predicted
GROUP BY actual, predicted ORDER BY occurrences DESC, actual, predicted;
