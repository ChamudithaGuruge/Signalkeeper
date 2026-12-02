-- SignalKeeper production queries for Impala/Hive on CDP.
-- Table and column names are PLACEHOLDERS: map them to the real NOC / OSS / inventory tables.
-- {db} is replaced with SK_IMPALA_DB.

-- name: towers
SELECT  s.site_id                              AS tower_id,
        s.site_name                            AS name,
        CAST(s.latitude  AS DOUBLE)            AS lat,
        CAST(s.longitude AS DOUBLE)            AS lon,
        COALESCE(b.capacity_ah, 0)             AS battery_ah,
        b.install_date                         AS battery_install_date,
        COALESCE(p.avg_dc_load_w, 2000)        AS load_w,
        COALESCE(u.unique_subs_7d, 0)          AS subscribers,
        CASE WHEN t.child_count > 0 THEN TRUE ELSE FALSE END AS is_hub,
        t.parent_site_id                       AS parent_hub,
        COALESCE(c.critical_type, '')          AS critical_site
FROM    {db}.site_master s
LEFT JOIN {db}.site_battery_inventory b ON b.site_id = s.site_id
LEFT JOIN (SELECT site_id, AVG(dc_load_w) AS avg_dc_load_w
           FROM {db}.site_power_kpi
           WHERE kpi_date >= DATE_SUB(NOW(), 14)
           GROUP BY site_id) p           ON p.site_id = s.site_id
LEFT JOIN (SELECT serving_site_id AS site_id, COUNT(DISTINCT msisdn) AS unique_subs_7d
           FROM {db}.cdr_cell_daily
           WHERE event_date >= DATE_SUB(NOW(), 7)
           GROUP BY serving_site_id) u   ON u.site_id = s.site_id
LEFT JOIN {db}.transmission_topology t  ON t.site_id = s.site_id
LEFT JOIN {db}.site_critical_poi c      ON c.site_id = s.site_id
WHERE   s.status = 'ON_AIR';

-- name: alarm_events
-- One row per mains-failure episode, with the site-down alarm (if any) and the mains restore.
SELECT  CONCAT(a.site_id, '_', CAST(UNIX_TIMESTAMP(a.raised_ts) AS STRING)) AS event_id,
        a.site_id                                                         AS tower_id,
        a.raised_ts                                                       AS mains_fail_ts,
        MIN(CASE WHEN d.alarm_name IN ('SITE_DOWN','CELL_OUT_OF_SERVICE') THEN d.raised_ts END) AS site_down_ts,
        a.cleared_ts                                                      AS mains_restore_ts
FROM    {db}.oss_alarms a
LEFT JOIN {db}.oss_alarms d
       ON d.site_id = a.site_id
      AND d.raised_ts BETWEEN a.raised_ts AND COALESCE(a.cleared_ts, NOW())
WHERE   a.alarm_name = 'MAINS_FAILURE'
  AND   a.raised_ts >= DATE_SUB(NOW(), 365)
GROUP BY a.site_id, a.raised_ts, a.cleared_ts;

-- name: generators
SELECT generator_id, depot, CAST(lat AS DOUBLE) AS lat, CAST(lon AS DOUBLE) AS lon, kva, status, fuel_l, burn_lph
FROM   {db}.mobile_generator_fleet
WHERE  status IN ('AVAILABLE', 'DEPLOYED');

-- name: tower_load_forecast
-- Output table of the usage time-series model (written by the on-prem Spark job). Read by signalkeeper/models.py.
-- CREATE TABLE {db}.tower_load_forecast (tower_id STRING, forecast_hour TIMESTAMP, load_w DOUBLE,
--        active_users INT, model_version STRING, generated_at TIMESTAMP) STORED AS PARQUET;
SELECT tower_id, forecast_hour, load_w, active_users FROM {db}.tower_load_forecast;

-- name: tower_revenue_forecast
-- Output table of the revenue-drop model: LKR lost for each hour the tower is off air.
-- CREATE TABLE {db}.tower_revenue_forecast (tower_id STRING, forecast_hour TIMESTAMP,
--        revenue_loss_lkr DOUBLE, model_version STRING, generated_at TIMESTAMP) STORED AS PARQUET;
SELECT tower_id, forecast_hour, revenue_loss_lkr FROM {db}.tower_revenue_forecast;

-- name: site_gensets
-- Fixed site diesel generators with the latest fuel reading (from site telemetry / fuel sensors).
SELECT g.site_id AS tower_id, f.fuel_l, g.burn_lph, f.reading_ts AS last_reading_ts
FROM   {db}.site_genset_inventory g
JOIN  (SELECT site_id, fuel_l, reading_ts,
              ROW_NUMBER() OVER (PARTITION BY site_id ORDER BY reading_ts DESC) AS rn
       FROM {db}.site_fuel_telemetry) f ON f.site_id = g.site_id AND f.rn = 1;

-- name: live_alarms
-- Open MAINS_FAILURE alarms right now (unplanned-cut mode). Re-run every 10-15 minutes.
SELECT site_id AS tower_id, alarm_name AS alarm, raised_ts
FROM   {db}.oss_alarms
WHERE  alarm_name = 'MAINS_FAILURE' AND cleared_ts IS NULL;
