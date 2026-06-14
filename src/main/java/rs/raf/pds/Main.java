package rs.raf.pds;

import org.apache.spark.api.java.JavaPairRDD;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.expressions.Window;
import org.apache.spark.sql.expressions.WindowSpec;
import scala.Tuple2;

import java.util.List;

import static org.apache.spark.sql.functions.*;

public class Main {

    public static void main(String[] args) {

        String basePath = args.length > 0 ? args[0] : ".";

        SparkSession spark = SparkSession.builder()
                .appName("NYC Taxi Analysis 2024-01")
                .getOrCreate();

        spark.sparkContext().setLogLevel("WARN");

        Dataset<Row> taxiTrips = spark.read()
                .parquet(basePath + "/yellow_tripdata_2024-01.parquet");

        Dataset<Row> taxiZones = spark.read()
                .option("header", true)
                .csv(basePath + "/taxi_zone_lookup.csv")
                .withColumnRenamed("LocationID", "ZoneID");

        computeRouteAverages(taxiTrips);
        computeAirportStats(taxiTrips, taxiZones);
        computeDailyTopZones(taxiTrips, taxiZones);
        computeMorningEfficiency(taxiTrips, taxiZones);

        spark.stop();
    }

    private static Dataset<Row> zoneMapping(Dataset<Row> zones) {
        return zones.select(
                col("ZoneID").alias("PULocationID"),
                col("Zone"),
                col("Borough")
        );
    }

    private static Dataset<Row> filterYear2024(Dataset<Row> trips) {
        return trips.filter(year(col("tpep_pickup_datetime")).equalTo(2024));
    }

    private static void computeRouteAverages(Dataset<Row> trips) {

        JavaRDD<Row> raw = trips
                .select("PULocationID", "DOLocationID", "total_amount")
                .javaRDD();

        JavaPairRDD<Tuple2<Integer, Integer>, Tuple2<Double, Integer>> paired = raw.mapToPair(r ->
                new Tuple2<>(
                        new Tuple2<>(
                                ((Number) r.get(0)).intValue(),
                                ((Number) r.get(1)).intValue()
                        ),
                        new Tuple2<>(
                                ((Number) r.get(2)).doubleValue(),
                                1
                        )
                )
        );

        JavaPairRDD<Tuple2<Integer, Integer>, Tuple2<Double, Integer>> reduced =
                paired.reduceByKey((a, b) ->
                        new Tuple2<>(a._1() + b._1(), a._2() + b._2())
                );

        JavaPairRDD<Tuple2<Integer, Integer>, Double> averages =
                reduced.mapValues(v -> v._1() / v._2());

        List<Tuple2<Tuple2<Integer, Integer>, Double>> top20 =
                averages
                        .mapToPair(x -> new Tuple2<>(x._2(), x))
                        .sortByKey(false)
                        .map(x -> x._2())
                        .take(20);

        System.out.println("\n=== Upit 1: Prosecna cena po paru lokacija (RDD) ===");

        for (Tuple2<Tuple2<Integer, Integer>, Double> t : top20) {
            Tuple2<Integer, Integer> route = t._1();

            System.out.printf("((%d,%d),%.3f)%n",
                    route._1(),
                    route._2(),
                    t._2());
        }
    }

    private static void computeAirportStats(Dataset<Row> trips, Dataset<Row> zones) {

        Dataset<Row> airportZones = zones
                .filter(col("Zone").contains("JFK")
                        .or(col("Zone").contains("LaGuardia"))
                        .or(col("Zone").contains("Newark")))
                .select(col("ZoneID").alias("DOLocationID"))
                .distinct();

        Dataset<Row> result = filterYear2024(trips)
                .join(airportZones, "DOLocationID")
                .groupBy("PULocationID")
                .count()
                .withColumnRenamed("count", "UkupnoVoznji")
                .join(zoneMapping(zones), "PULocationID")
                .select("Zone", "Borough", "UkupnoVoznji")
                .orderBy(desc("UkupnoVoznji"));

        System.out.println("\n=== Upit 2: Polasci ka aerodromu po zoni ===");
        result.show(false);
    }

    private static void computeDailyTopZones(Dataset<Row> trips, Dataset<Row> zones) {

        Dataset<Row> daily = filterYear2024(trips)
                .groupBy(
                        to_date(col("tpep_pickup_datetime")).alias("Datum"),
                        col("PULocationID")
                )
                .agg(avg("trip_distance").alias("Prosecna Duzina Voznje"));

        WindowSpec w = Window.partitionBy("Datum")
                .orderBy(desc("Prosecna Duzina Voznje"));

        Dataset<Row> result = daily
                .withColumn("rnk", row_number().over(w))
                .filter(col("rnk").equalTo(1))
                .drop("rnk")
                .join(zoneMapping(zones), "PULocationID")
                .select("Zone", "Borough", "Datum", "Prosecna Duzina Voznje")
                .orderBy("Datum");

        System.out.println("\n=== Upit 3: Zona sa najvecom prosecnom distancom po danu ===");
        result.show(false);
    }

    private static void computeMorningEfficiency(Dataset<Row> trips, Dataset<Row> zones) {

        Dataset<Row> filtered = trips
                .filter(year(col("tpep_pickup_datetime")).equalTo(2024))
                .filter(hour(col("tpep_pickup_datetime")).between(9, 11))
                .withColumn("Datum", to_date(col("tpep_pickup_datetime")))
                .select("PULocationID", "tpep_pickup_datetime", "Datum");

        WindowSpec w = Window
                .partitionBy("PULocationID", "Datum")
                .orderBy("tpep_pickup_datetime");

        Dataset<Row> withLag = filtered
                .withColumn("Prev", lag(col("tpep_pickup_datetime"), 1).over(w))
                .filter(col("Prev").isNotNull())
                .withColumn("PauseSec",
                        expr("unix_timestamp(tpep_pickup_datetime) - unix_timestamp(Prev)"))
                .filter(col("PauseSec").gt(0));

        Dataset<Row> avg = withLag
                .groupBy("PULocationID")
                .agg(avg("PauseSec").alias("ProsecnaPauzaSec"));

        Dataset<Row> result = avg
                .join(zones, avg.col("PULocationID").equalTo(zones.col("ZoneID")))
                .select("Zone", "Borough", "ProsecnaPauzaSec")
                .orderBy("ProsecnaPauzaSec");

        System.out.println("\n=== Upit 4: Najbolja zona za taksiranje (9-12h) ===");
        result.show(false);
    }
}